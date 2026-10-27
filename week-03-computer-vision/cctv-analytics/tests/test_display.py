from cctv.visualize import fit_size


def test_4k_frame_is_scaled_down_keeping_aspect_ratio():
    assert fit_size(3840, 2160, 1280, 720) == (1280, 720)


def test_portrait_video_fits_height():
    assert fit_size(1080, 1920, 1280, 720) == (405, 720)


def test_small_frame_is_never_upscaled():
    assert fit_size(640, 480, 1280, 720) == (640, 480)


def test_exact_fit_unchanged():
    assert fit_size(1280, 720, 1280, 720) == (1280, 720)
