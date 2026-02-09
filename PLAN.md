# SegSmall: Speed & Accuracy Improvement Plan

This document identifies concrete issues in the current codebase and proposes targeted changes to improve both inference/training **speed** and segmentation **accuracy**.

---

## Part 1: Speed Improvements

### 1.1 Disable Debug Mode in Training (`train/train_net.py:42`)

**Problem:** `torch.autograd.set_detect_anomaly(True)` is enabled. This wraps every autograd operation with error-checking overhead, significantly slowing down both forward and backward passes.

**Fix:** Remove or gate it behind a `--debug` flag.

```python
# Remove this line for production training:
torch.autograd.set_detect_anomaly(True)
```

**Expected impact:** 10-20% faster training, zero code complexity.

---

### 1.2 Add Automatic Mixed Precision (AMP) Training (`train/train_net.py`)

**Problem:** All computation uses float32. Modern GPUs (Volta+) have Tensor Cores that run float16 operations 2-3x faster.

**Fix:** Wrap training with `torch.cuda.amp.autocast` and use `GradScaler`.

```python
scaler = torch.cuda.amp.GradScaler()

for batch in loader_train:
    inputs, targets = inputs.to(device), targets.to(device)
    optimizer.zero_grad(set_to_none=True)

    with torch.cuda.amp.autocast():
        outputs = self.net(inputs)
        loss = criterion(outputs, targets.squeeze(1).long())

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

**Expected impact:** 1.5-2.5x faster training, marginal memory savings allowing larger batch sizes.

---

### 1.3 Remove Redundant SE Blocks in `non_bottleneck_1d` (`model/SegSmall.py:81`)

**Problem:** Every `non_bottleneck_1d` block instantiates its own SE block (line 81, applied at line 100). There are also stage-level SE blocks at the encoder level (lines 128-129). This means SE attention is computed **13 times per-block + 2 times per-stage = 15 total** SE operations per forward pass. Each SE block requires a global average pool + 2 FC layers + sigmoid. This is a significant compute overhead for a model targeting edge deployment.

**Fix:** Remove the per-block SE blocks from `non_bottleneck_1d`. Keep only the stage-level SE blocks in the `Encoder` class (lines 128-129), which already provide channel recalibration at the right granularity.

```python
class non_bottleneck_1d(nn.Module):
    def __init__(self, chann, dropprob, dilation):
        super().__init__()
        self.conv3x1_1 = ...
        self.conv1x3_1 = ...
        self.bn1 = ...
        self.conv3x1_2 = ...
        self.conv1x3_2 = ...
        self.bn2 = ...
        self.dropout = nn.Dropout2d(dropprob)
        # REMOVED: self.se = SEBlock(chann)

    def forward(self, input):
        output = self.conv3x1_1(input)
        output = F.relu(output)
        output = self.conv1x3_1(output)
        output = self.bn1(output)
        output = F.relu(output)
        output = self.conv3x1_2(output)
        output = F.relu(output)
        output = self.conv1x3_2(output)
        output = self.bn2(output)
        if self.dropout.p != 0:
            output = self.dropout(output)
        # REMOVED: output = self.se(output)
        return F.relu(output + input)
```

**Expected impact:** ~15-20% faster forward pass, fewer parameters. Accuracy should remain similar or improve since stage-level SE is more effective than per-block SE.

---

### 1.4 Fix Redundant ReLU Activations (`model/SegSmall.py:62,84-102`)

**Problem:** `DepthwiseSeparableConv.forward()` already ends with `F.relu(x)` (line 62). Then `non_bottleneck_1d.forward()` applies another `F.relu(output)` immediately after each call (lines 87, 90, 92, 94). Consecutive ReLU(ReLU(x)) is mathematically identical to a single ReLU(x) -- the second is wasted compute and prevents potential BN/ReLU fusion optimizations.

**Fix:** Either remove the ReLU from `DepthwiseSeparableConv` (making it a pure conv+bn block), or remove the explicit ReLUs in `non_bottleneck_1d`. The cleaner approach is to remove activation from `DepthwiseSeparableConv` and let the caller control activation:

```python
class DepthwiseSeparableConv(nn.Module):
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return x  # No ReLU here; caller decides
```

**Expected impact:** Small but measurable (~2-5% forward speed), cleaner gradient flow.

---

### 1.5 Restore Asymmetric (3x1 / 1x3) Factored Convolutions (`model/SegSmall.py:69-75`)

**Problem:** The original ERFNet uses true asymmetric factored convolutions: separate `(3,1)` and `(1,3)` kernels. SegSmall replaces these with `DepthwiseSeparableConv` using a `3x3` kernel. A 3x3 depthwise conv has 9 multiply-adds per output pixel vs. 3+3=6 for a (3,1)+(1,3) pair. With 13 blocks, this adds up.

Additionally, the naming `conv3x1_1` and `conv1x3_1` is misleading because both are full 3x3 depthwise separable convolutions.

**Fix:** Use true asymmetric factored depthwise separable convolutions:

```python
class AsymmetricDepthwiseSeparableConv(nn.Module):
    def __init__(self, channels, dilation=1, direction='horizontal'):
        super().__init__()
        if direction == 'horizontal':
            kernel, padding = (1, 3), (0, dilation)
        else:  # vertical
            kernel, padding = (3, 1), (dilation, 0)
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=kernel,
                                    padding=padding, dilation=dilation,
                                    groups=channels, bias=False)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels, eps=1e-3)
```

**Expected impact:** ~10-15% faster per-block, aligns with the original ERFNet design intent, maintains or improves accuracy.

---

### 1.6 Compute IoU on GPU (`utils/IoU.py`)

**Problem:** `iouCalc.calculate_batch_iou()` moves predictions and targets to CPU, converts to numpy, and loops over classes in Python. This forces a GPU-CPU sync and is extremely slow relative to keeping the computation on GPU.

**Fix:** Rewrite using pure PyTorch tensor operations on GPU:

```python
def calculate_batch_iou(self, predictions, targets, num_classes, smooth=1e-6):
    preds = predictions.argmax(dim=1)  # stays on GPU
    targets = targets.squeeze(1)

    iou_per_class = torch.zeros(num_classes, device=predictions.device)
    for c in range(num_classes):
        pred_c = (preds == c)
        target_c = (targets == c)
        intersection = (pred_c & target_c).sum().float()
        union = (pred_c | target_c).sum().float()
        iou_per_class[c] = (intersection + smooth) / (union + smooth)

    iou_percent = iou_per_class * 100
    return iou_percent, iou_percent.mean().item()
```

Or even better, fully vectorized with `torch.scatter_add`.

**Expected impact:** 5-10x faster validation step.

---

### 1.7 DataLoader and CUDA Optimizations (`train/train_net.py`)

**Problem:** Several standard PyTorch performance settings are missing.

**Fixes:**

| Change | Location | Impact |
|--------|----------|--------|
| `pin_memory=True` in DataLoader | `train_net.py:120-121` | Faster CPU→GPU transfer |
| `persistent_workers=True` in DataLoader | `train_net.py:120-121` | Avoid worker restart each epoch |
| `torch.backends.cudnn.benchmark = True` | `train_net.py` (init) | Auto-tune cuDNN kernels for fixed input size |
| `optimizer.zero_grad(set_to_none=True)` | `train_net.py:193` | Faster than zeroing tensors |
| Remove `torch.cuda.empty_cache()` calls | `train_net.py:176,222` | Avoid forced sync; let PyTorch manage cache |
| `drop_last=True` for training DataLoader | `train_net.py:120` | Avoid small last batch (BN issues) |

**Expected combined impact:** 10-20% faster training.

---

### 1.8 Remove Double Batch Normalization (`model/SegSmall.py:56,72,77`)

**Problem:** `DepthwiseSeparableConv` contains a BatchNorm (line 56). Then `non_bottleneck_1d` adds another BatchNorm after the pair of `DepthwiseSeparableConv` calls (lines 72, 77). Consecutive BN→ReLU→BN is redundant -- the first BN's normalization is undone by the second BN's affine transform.

**Fix:** Remove the extra `self.bn1` and `self.bn2` from `non_bottleneck_1d`, since `DepthwiseSeparableConv` already contains BN. Or, remove BN from `DepthwiseSeparableConv` and keep only the stage-level BN in `non_bottleneck_1d`.

**Expected impact:** ~5% faster forward pass, cleaner normalization statistics.

---

## Part 2: Accuracy Improvements

### 2.1 Add Skip Connections Between Encoder and Decoder (`model/SegSmall.py`)

**Problem:** SegSmall uses a pure encoder-decoder structure with no skip connections. The encoder progressively loses spatial detail through downsampling, and the decoder must reconstruct it from the low-resolution bottleneck alone. This is the single biggest accuracy bottleneck.

**Fix:** Add U-Net-style skip connections that concatenate (or add) encoder features to the corresponding decoder stage:

```python
class SegSmall(nn.Module):
    def forward(self, input):
        # Encoder stages
        x_16ch = self.encoder.initial_block(input)      # 512x256, 16ch
        x_64ch = self.encoder.stage1(x_16ch)             # 256x128, 64ch
        x_128ch = self.encoder.stage2(x_64ch)            # 128x64, 128ch

        # Decoder with skip connections
        d1 = self.decoder.up1(x_128ch)                   # 256x128, 64ch
        d1 = d1 + x_64ch                                 # Skip connection (add)
        d1 = self.decoder.refine1(d1)

        d2 = self.decoder.up2(d1)                        # 512x256, 16ch
        d2 = d2 + x_16ch                                 # Skip connection (add)
        d2 = self.decoder.refine2(d2)

        return self.decoder.output_conv(d2)
```

This requires refactoring the encoder to expose intermediate features. Using addition (not concatenation) avoids increasing channel counts.

**Expected impact:** +3-7% mIoU improvement. This is the single most impactful accuracy change.

---

### 2.2 Stronger Data Augmentation (`utils/Dataset.py`)

**Problem:** Current augmentation is minimal: only horizontal flip (50%) and +/-2px translation. Semantic segmentation models need aggressive augmentation to generalize well.

**Fix:** Add standard segmentation augmentations:

```python
class MyCoTransform(object):
    def __call__(self, input, target):
        if self.augment:
            # Random scale: 0.5x to 2.0x
            scale = random.uniform(0.5, 2.0)
            new_h = int(self.size[1] * scale)
            new_w = int(self.size[0] * scale)
            input = Resize((new_h, new_w), Image.BILINEAR)(input)
            target = Resize((new_h, new_w), Image.NEAREST)(target)

            # Random crop to target size (instead of resize)
            i, j, h, w = RandomCrop.get_params(input, self.size[::-1])
            input = TF.crop(input, i, j, h, w)
            target = TF.crop(target, i, j, h, w)

            # Horizontal flip
            if random.random() < 0.5:
                input = TF.hflip(input)
                target = TF.hflip(target)

            # Color jitter (image only, not label)
            input = ColorJitter(brightness=0.2, contrast=0.2,
                                saturation=0.2, hue=0.1)(input)

            # Random Gaussian blur
            if random.random() < 0.3:
                input = GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))(input)
```

**Expected impact:** +2-5% mIoU. Reduces overfitting significantly.

---

### 2.3 Increase Training Duration and Fix Learning Rate Schedule (`train/train_net.py`)

**Problem:** Default is only 15 epochs. Semantic segmentation models typically need 200-500 epochs. The poly learning rate schedule used (`pow((1 - epoch/total), 0.9)`) is designed for long training.

Also, the default learning rate is 0.005, which is aggressive for Adam. Common practice for segmentation with Adam is 1e-4 to 5e-4.

**Fixes:**
- Change default epochs from 15 to at least 200
- Change default learning rate from 0.005 to 5e-4
- Add a linear warmup for the first 5-10 epochs

```python
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--learning-rate", type=float, default=5e-4)
parser.add_argument("--warmup-epochs", type=int, default=5)
```

**Expected impact:** +5-10% mIoU from longer training, +1-2% from LR warmup.

---

### 2.4 Use Combined Loss Function (`train/train_net.py:126`)

**Problem:** Only using `CrossEntropyLoss`. Cross-entropy optimizes per-pixel classification accuracy, which doesn't directly optimize IoU. Rare classes can be overwhelmed despite class weighting.

**Fix:** Combine Cross-Entropy with Dice Loss or Lovász-Softmax loss:

```python
class CombinedLoss(nn.Module):
    def __init__(self, weights, ignore_index=255, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce = CrossEntropyLoss(weight=weights, ignore_index=ignore_index)
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def dice_loss(self, pred, target, num_classes, smooth=1.0):
        pred = F.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        dice = (2 * intersection + smooth) / (union + smooth)
        return 1 - dice.mean()

    def forward(self, pred, target):
        return self.ce_weight * self.ce(pred, target) + \
               self.dice_weight * self.dice_loss(pred, target, pred.shape[1])
```

**Expected impact:** +1-3% mIoU, especially on underrepresented classes.

---

### 2.5 Add Auxiliary Loss from Encoder (`model/SegSmall.py:125`)

**Problem:** The encoder has an `output_conv` (line 125) that maps encoder features to `num_classes`, but it's never used during training (only when `predict=True`). This is a wasted opportunity for deep supervision.

**Fix:** During training, compute an auxiliary loss from the encoder output at 1/8 resolution and add it (weighted) to the main decoder loss:

```python
# In training loop:
encoder_out = model.encoder(inputs, predict=True)  # 128x64 resolution
decoder_out = model.decoder(model.encoder(inputs))  # 512x256 resolution

# Downsample targets for auxiliary loss
targets_small = F.interpolate(targets.unsqueeze(1).float(),
                               size=encoder_out.shape[2:],
                               mode='nearest').squeeze(1).long()

loss = criterion(decoder_out, targets) + 0.4 * criterion(encoder_out, targets_small)
```

**Expected impact:** +1-2% mIoU, better gradient flow to encoder.

---

### 2.6 Increase Input Resolution

**Problem:** Current training resolution is 512x256 (1/4 of Cityscapes native 2048x1024). Fine details like poles, traffic signs, and pedestrians are severely downsampled.

**Fix:** Increase training resolution to at least 1024x512:

```python
class MyCoTransform(object):
    def __init__(self, augment=True, size=(1024, 512)):
```

This requires ensuring the model handles the larger resolution (it will -- the architecture is fully convolutional). Batch size may need to decrease due to memory.

**Expected impact:** +3-5% mIoU, especially on small object classes.

---

### 2.7 Proper Weight Initialization (`model/SegSmall.py`)

**Problem:** No explicit weight initialization. PyTorch defaults (Kaiming uniform for Conv2d, uniform for Linear) are reasonable but not optimal for this architecture.

**Fix:** Add Kaiming/He initialization for convolutions, constant init for BN:

```python
def _init_weights(self):
    for m in self.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
```

**Expected impact:** +0.5-1% mIoU, faster convergence.

---

### 2.8 IoU Metric Fix: Handle Absent Classes (`utils/IoU.py`)

**Problem:** The smooth factor `1e-6` gives near-100% IoU for classes with zero predictions and zero targets. This inflates mIoU during validation. If a class is absent from both prediction and ground truth in a batch, it should be excluded from the mean.

**Fix:**

```python
valid_mask = (union > 0)  # Only include classes present in this batch
iou_per_class[~valid_mask] = float('nan')
mean_iou = torch.nanmean(iou_per_class) * 100
```

**Expected impact:** More accurate mIoU reporting. May appear to decrease mIoU numerically (since inflated classes are excluded), but gives a true picture of model performance.

---

## Part 3: Bug Fixes (Affecting Both Speed & Accuracy)

### 3.1 Fix `save_dir` Creation (`train/train_net.py:47`)

**Problem:** When `save_dir` doesn't exist, the code creates `"train_data"` instead of `self.save_dir`:

```python
if not os.path.exists(self.save_dir):
    os.makedirs("train_data")  # BUG: should be self.save_dir
```

**Fix:**
```python
if not os.path.exists(self.save_dir):
    os.makedirs(self.save_dir, exist_ok=True)
```

---

### 3.2 Fix `init_epoch` Being Overwritten (`train/train_net.py:150`)

**Problem:** `init_epoch` is set from `resume_training()` (line 133) when resuming, but then unconditionally overwritten to 1 at line 150:

```python
if self.is_resume_train:
    init_epoch = load_model.resume_training(...)  # line 133

init_epoch = 1  # line 150 -- always overwrites!
```

**Fix:**
```python
if not self.is_resume_train:
    init_epoch = 1
```

---

### 3.3 Fix Checkpoint Path Inconsistency (`utils/LoadModel.py:23,29`)

**Problem:** Two different path constructions:
- Line 23: `save_dir + '/' + checkpoint_file` (used for existence check)
- Line 29: `save_dir + checkpoint_file` (used for loading, missing separator)

**Fix:** Use consistent path joining:
```python
filenameCheckpoint = os.path.join(save_dir, checkpoint_file)
```

---

## Part 4: Implementation Priority

Ranked by **impact-to-effort ratio** (do these first):

| Priority | Change | Speed | Accuracy | Effort |
|----------|--------|-------|----------|--------|
| 1 | Disable anomaly detection (1.1) | +15% | - | Trivial |
| 2 | Fix bugs (3.1, 3.2, 3.3) | - | Indirect | Trivial |
| 3 | DataLoader optimizations (1.7) | +15% | - | Low |
| 4 | GPU IoU computation (1.6) | +validation | - | Low |
| 5 | Remove per-block SE (1.3) | +15-20% | ~same | Low |
| 6 | Fix redundant ReLU (1.4) | +3% | ~same | Low |
| 7 | Fix double BN (1.8) | +5% | +slight | Low |
| 8 | Add AMP training (1.2) | +2x | - | Medium |
| 9 | Stronger augmentation (2.2) | - | +3-5% | Medium |
| 10 | Add skip connections (2.1) | - | +3-7% | Medium |
| 11 | Increase epochs + fix LR (2.3) | - | +5-10% | Low |
| 12 | Combined loss (2.4) | - | +1-3% | Medium |
| 13 | Asymmetric convolutions (1.5) | +10% | +slight | Medium |
| 14 | Auxiliary loss (2.5) | - | +1-2% | Medium |
| 15 | Increase resolution (2.6) | -speed | +3-5% | Low |
| 16 | Weight initialization (2.7) | - | +0.5-1% | Low |
| 17 | Fix IoU metric (2.8) | - | Correct | Low |

**Estimated combined impact:**
- **Speed:** 2-3x faster training, 20-30% faster inference
- **Accuracy:** +10-20% mIoU improvement (cumulative)
