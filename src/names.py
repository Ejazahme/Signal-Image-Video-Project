codec_names = {
    "jpeg": "JPEG",
    "jpeg2000": "JPEG2000",
    "mini_jpeg": "mini-JPEG",
    "mini_jpeg_deblock": "mini-JPEG + deblocking",
    "mini_jpeg_blur": "mini-JPEG + blur",
    "bmshj2018": "bmshj2018",
    "mbt2018": "mbt2018",
    "cheng2020": "cheng2020",
}
metric_labels = {"psnr": "PSNR", "ssim": "SSIM", "msssim": "MS-SSIM", "lpips": "LPIPS", "lpips_vgg": "LPIPS-VGG", "blocking": "blocking"}


def codec(name):
    return codec_names.get(name, name)


def metric(name):
    return metric_labels.get(name, name)
