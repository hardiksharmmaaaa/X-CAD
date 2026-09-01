import cv2
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import rotate


def load_ct_volume(file_path: str) -> np.ndarray:
    """Loads a 3D CT volume (.nii, .nii.gz, .mhd, .nrrd) into a 3D NumPy array."""
    itk_img = sitk.ReadImage(file_path)
    volume = sitk.GetArrayFromImage(itk_img)  # Returns shape (Z, Y, X)
    return volume


def generate_2d_projection(
    volume: np.ndarray, pitch: float = 0.0, yaw: float = 0.0, method: str = "sum"
) -> np.ndarray:
    """Rotates a 3D CT volume by pitch/yaw angles and projects it into 2D.

    Args:
        volume: 3D array of CT attenuation values (Hounsfield units or raw
          density).
        pitch: Elevation angle in degrees (rotation around X-axis).
        yaw: Azimuth angle in degrees (rotation around Y-axis).
        method: 'sum' for Beer-Lambert ray-sum (standard X-ray) or 'mip' for
          Max Intensity.

    Returns:
        2D uint8 image (0-255 grayscale).
    """
    # Clamp negative Hounsfield values (e.g., air) to 0 before projection
    processed_vol = np.maximum(volume, 0)

    # Rotate around pitch (axes Y, Z) and yaw (axes X, Z)
    if pitch != 0:
        processed_vol = rotate(
            processed_vol, pitch, axes=(0, 1), reshape=False, order=1
        )
    if yaw != 0:
        processed_vol = rotate(
            
            processed_vol, yaw, axes=(0, 2), reshape=False, order=1
        )

    # Perform ray integration along the Z-axis (axis 0)
    if method.lower() == "sum":
        # Simulates integrated optical density / attenuation along ray paths
        projection = np.sum(processed_vol, axis=0)
    elif method.lower() == "mip":
        # Maximum Intensity Projection (useful for dense metallic objects)
        projection = np.max(processed_vol, axis=0)
    else:
        raise ValueError("Supported projection methods: 'sum', 'mip'.")

    # Normalize to 0-255 uint8 grayscale image
    proj_min, proj_max = projection.min(), projection.max()
    if proj_max > proj_min:
        normalized = (projection - proj_min) / (proj_max - proj_min) * 255.0
    else:
        normalized = np.zeros_like(projection)

    return normalized.astype(np.uint8)


def batch_generate_projections(
    volume_path: str,
    output_dir: str = "./projections",
    num_views: int = 12,
    method: str = "sum",
):
    """Generates 2D projections across evenly distributed yaw angles."""
    import os

    os.makedirs(output_dir, exist_ok=True)

    # Load 3D volume
    volume = load_ct_volume(volume_path)

    # Generate projections across 360 degrees
    angles = np.linspace(0, 360, num_views, endpoint=False)
    for idx, yaw_angle in enumerate(angles):
        proj_2d = generate_2d_projection(
            volume, pitch=10.0, yaw=yaw_angle, method=method
        )

        out_path = os.path.join(
            output_dir, f"proj_view_{idx:03d}_yaw_{int(yaw_angle)}deg.png"
        )
        cv2.imwrite(out_path, proj_2d)
        print(f"Saved: {out_path} (Shape: {proj_2d.shape})")


# Example Usage
if __name__ == "__main__":
    # Replace with path to your CT volume file
    # batch_generate_projections("prohibited_item_ct.nii.gz", num_views=8)
    pass