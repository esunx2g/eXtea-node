import torch
import numpy as np
import cv2


# -----------------------------
# Noise Levels
# -----------------------------
NOISE_LEVELS = {
    "gaussian": {
        "sigma": 0.15
    },
    "salt_pepper": {
        "amount": 0.08
    },
    "speckle": {
        "sigma": 0.5
    },
    "perlin": {
        "grid_size": 8,
        "strength": 0.4
    },
    "gabor": {
        "ksize": 31,
        "strength": 0.8
    },
    "jpeg": {
        "quality": 6
    },
    "adversarial": {
        "eps": 0.01
    }
}


# -----------------------------
# 1. Gaussian Noise
# -----------------------------
def gaussian_noise(img, sigma):
    if img.dim() == 3:
        noise = torch.randn_like(img) * sigma
    else:
        noise = torch.randn_like(img[0]).unsqueeze(0) * sigma

    return torch.clamp(img + noise, 0.0, 1.0)


# -----------------------------
# 2. Salt and Pepper Noise
# -----------------------------
def salt_pepper_noise(img, amount):
    noisy = img.clone()

    if img.dim() == 3:
        _, h, w = img.shape
    else:
        _, _, h, w = img.shape

    rand_map = torch.rand(
        (h, w),
        device=img.device,
        dtype=img.dtype
    )

    pepper_mask = rand_map < (amount / 2)
    salt_mask = rand_map > (1 - amount / 2)

    if img.dim() == 3:
        noisy[:, pepper_mask] = 0.0
        noisy[:, salt_mask] = 1.0
    else:
        pepper_mask = pepper_mask.view(1, 1, h, w)
        salt_mask = salt_mask.view(1, 1, h, w)

        noisy = torch.where(
            pepper_mask,
            torch.zeros_like(noisy),
            noisy
        )

        noisy = torch.where(
            salt_mask,
            torch.ones_like(noisy),
            noisy
        )

    return noisy


# -----------------------------
# 3. Speckle Noise
# -----------------------------
def speckle_noise(img, sigma):
    if img.dim() == 3:
        noise = torch.randn_like(img) * sigma
    else:
        noise = torch.randn_like(img[0]).unsqueeze(0) * sigma

    return torch.clamp(img + img * noise, 0.0, 1.0)


# -----------------------------
# Perlin helper functions
# -----------------------------
def fade(t):
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def lerp(a, b, t):
    return a + t * (b - a)


def generate_perlin_2d(height, width, grid_size, device):
    gh = grid_size + 1
    gw = grid_size + 1

    angles = torch.rand((gh, gw), device=device) * 2 * np.pi

    gradients = torch.stack(
        (torch.cos(angles), torch.sin(angles)),
        dim=-1
    )

    ys = torch.linspace(
        0,
        grid_size - 1e-6,
        height,
        device=device
    )

    xs = torch.linspace(
        0,
        grid_size - 1e-6,
        width,
        device=device
    )

    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    x0 = torch.floor(xx).long()
    y0 = torch.floor(yy).long()
    x1 = x0 + 1
    y1 = y0 + 1

    sx = xx - x0.float()
    sy = yy - y0.float()

    g00 = gradients[y0, x0]
    g10 = gradients[y0, x1]
    g01 = gradients[y1, x0]
    g11 = gradients[y1, x1]

    d00 = torch.stack((sx, sy), dim=-1)
    d10 = torch.stack((sx - 1.0, sy), dim=-1)
    d01 = torch.stack((sx, sy - 1.0), dim=-1)
    d11 = torch.stack((sx - 1.0, sy - 1.0), dim=-1)

    n00 = (g00 * d00).sum(dim=-1)
    n10 = (g10 * d10).sum(dim=-1)
    n01 = (g01 * d01).sum(dim=-1)
    n11 = (g11 * d11).sum(dim=-1)

    u = fade(sx)
    v = fade(sy)

    nx0 = lerp(n00, n10, u)
    nx1 = lerp(n01, n11, u)
    nxy = lerp(nx0, nx1, v)

    nxy = nxy - nxy.mean()
    nxy = nxy / (nxy.std() + 1e-8)

    return nxy


# -----------------------------
# 4. Real Perlin Noise
# -----------------------------
def perlin_noise(img, grid_size, strength):
    if img.dim() == 3:
        c, h, w = img.shape
    else:
        _, c, h, w = img.shape

    noise = generate_perlin_2d(
        height=h,
        width=w,
        grid_size=grid_size,
        device=img.device
    )

    if img.dim() == 3:
        noise = noise.unsqueeze(0).repeat(c, 1, 1)
    else:
        noise = noise.view(1, 1, h, w)

    return torch.clamp(img + noise * strength, 0.0, 1.0)


# -----------------------------
# 5. Gabor Noise
# -----------------------------
def gabor_noise(img, ksize, strength):
    if img.dim() == 3:
        c, h, w = img.shape
    else:
        _, c, h, w = img.shape

    theta = np.random.uniform(0, np.pi)

    kernel = cv2.getGaborKernel(
        (ksize, ksize),
        sigma=4,
        theta=theta,
        lambd=10,
        gamma=0.5,
        psi=0,
        ktype=cv2.CV_32F
    )

    noise = cv2.resize(kernel, (w, h))

    noise = torch.tensor(
        noise,
        dtype=torch.float32,
        device=img.device
    )

    noise = noise - noise.mean()
    noise = noise / (noise.std() + 1e-8)

    if img.dim() == 3:
        noise = noise.unsqueeze(0).repeat(c, 1, 1)
    else:
        noise = noise.view(1, 1, h, w)

    return torch.clamp(img + noise * strength, 0.0, 1.0)


# -----------------------------
# 6. JPEG Compression Noise
# -----------------------------
def jpeg_noise(img, quality):
    img_cpu = img.detach().cpu().clamp(0.0, 1.0)

    img_np = (
        img_cpu.permute(1, 2, 0).numpy() * 255.0
    ).astype(np.uint8)

    img_np_bgr = cv2.cvtColor(
        img_np,
        cv2.COLOR_RGB2BGR
    )

    encode_param = [
        int(cv2.IMWRITE_JPEG_QUALITY),
        quality
    ]

    success, encimg = cv2.imencode(
        ".jpg",
        img_np_bgr,
        encode_param
    )

    if not success:
        return img

    decimg_bgr = cv2.imdecode(
        encimg,
        cv2.IMREAD_COLOR
    )

    decimg_rgb = cv2.cvtColor(
        decimg_bgr,
        cv2.COLOR_BGR2RGB
    )

    decimg = torch.tensor(
        decimg_rgb / 255.0,
        dtype=torch.float32,
        device=img.device
    )

    decimg = decimg.permute(2, 0, 1)

    return torch.clamp(decimg, 0.0, 1.0)


# -----------------------------
# 7. Adversarial Noise (FGSM)
# -----------------------------
def adversarial_noise(model, img, label, normalize_fn, eps):
    model.eval()

    if not torch.is_tensor(label):
        label = torch.tensor(
            label,
            device=img.device,
            dtype=torch.long
        )
    else:
        label = label.to(img.device).long()

    if label.dim() == 0:
        label = label.unsqueeze(0)

    adv_img = img.clone().detach().to(img.device)
    adv_img.requires_grad_(True)

    normalized_input = normalize_fn(adv_img).unsqueeze(0)
    output = model(normalized_input)

    loss = torch.nn.functional.cross_entropy(
        output,
        label
    )

    model.zero_grad()

    if adv_img.grad is not None:
        adv_img.grad.zero_()

    loss.backward()

    grad = adv_img.grad.data
    adv = adv_img + eps * grad.sign()
    adv = torch.clamp(adv, 0.0, 1.0)

    return adv.detach()


# -----------------------------
# Unified Interface
# -----------------------------
def apply_noise(img, noise_type, **kwargs):
    if noise_type not in NOISE_LEVELS:
        raise ValueError(f"Unknown noise type: {noise_type}")

    level = NOISE_LEVELS[noise_type]

    if noise_type == "gaussian":
        return gaussian_noise(
            img,
            sigma=level["sigma"]
        )

    elif noise_type == "salt_pepper":
        return salt_pepper_noise(
            img,
            amount=level["amount"]
        )

    elif noise_type == "speckle":
        return speckle_noise(
            img,
            sigma=level["sigma"]
        )

    elif noise_type == "gabor":
        return gabor_noise(
            img,
            ksize=level["ksize"],
            strength=level["strength"]
        )

    elif noise_type == "perlin":
        return perlin_noise(
            img,
            grid_size=level["grid_size"],
            strength=level["strength"]
        )

    elif noise_type == "jpeg":
        return jpeg_noise(
            img,
            quality=level["quality"]
        )

    elif noise_type == "adversarial":
        return adversarial_noise(
            model=kwargs["model"],
            img=img,
            label=kwargs["label"],
            normalize_fn=kwargs["normalize_fn"],
            eps=level["eps"]
        )