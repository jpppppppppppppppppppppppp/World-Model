import numpy as np
from abc import ABC, abstractmethod
from torch.utils.data import Dataset
from PIL import Image, ImageFile

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True


class BaseDataset(Dataset, ABC):
    """Base dataset class for training. Subclasses implement get_data()."""

    def __init__(
        self,
        common_config,
    ):
        super().__init__()
        self.image_size = common_config.image_size
        self.patch_size = common_config.patch_size

    def __len__(self):
        return self.len_train

    def __getitem__(self, idx_tuple):
        seq_index, img_per_seq, aspect_ratio = idx_tuple
        return self.get_data(
            seq_index=seq_index, img_per_seq=img_per_seq, aspect_ratio=aspect_ratio
        )

    @abstractmethod
    def get_data(
        self, seq_index: int = 0, img_per_seq: int = 10, aspect_ratio: float = 1.0
    ) -> dict:
        pass

    def get_target_shape(self, aspect_ratio):
        """
        Calculate the target shape based on the given aspect ratio.

        Args:
            aspect_ratio: Target aspect ratio

        Returns:
            numpy.ndarray: Target image shape [height, width]
        """
        # short_size = int(self.image_size * aspect_ratio)
        # small_size = self.patch_size

        # # ensure the input shape is friendly to vision transformer
        # if short_size % small_size != 0:
        #     short_size = (short_size // small_size) * small_size

        # image_shape = np.array([short_size, self.image_size])
        # return image_shape
        return np.array([self.image_size, self.image_size])

    def process_one_image(
        self,
        image: np.ndarray,
        target_image_shape: np.ndarray,
    ) -> np.ndarray:
        """Center-crop to target aspect ratio, then resize to target shape."""
        h, w = image.shape[:2]
        th, tw = target_image_shape
        target_aspect = tw / th

        # Center crop to match target aspect ratio
        current_aspect = w / h
        if current_aspect > target_aspect:
            new_w = int(h * target_aspect)
            offset = (w - new_w) // 2
            image = image[:, offset : offset + new_w]
        else:
            new_h = int(w / target_aspect)
            offset = (h - new_h) // 2
            image = image[offset : offset + new_h, :]

        # Resize
        image = np.array(Image.fromarray(image).resize((tw, th), Image.BILINEAR))
        return image
