"""
Coordinate frame transformations for CAST pose estimation pipeline.

COORDINATE FRAME DOCUMENTATION
==============================

This module provides utilities for converting between coordinate frames.

UNIFIED COORDINATE SYSTEM: MoGe/OpenCV Camera Frame
---------------------------------------------------
The CAST pipeline uses MoGe/OpenCV coordinates CONSISTENTLY throughout:
   - +X: right
   - +Y: down
   - +Z: forward (into the scene, positive depth)
   - Origin: camera optical center

This is the native output format of MoGe depth estimation and matches
standard OpenCV camera conventions.

OTHER COORDINATE FRAMES (for reference/conversion utilities):

1. OpenGL/Blender Camera Frame:
   - +X: right
   - +Y: up
   - -Z: forward (camera looks down -Z axis)
   - Conversion: scene_to_opengl() / opengl_to_scene()
   - Note: Objects in front of camera have NEGATIVE Z values

2. PyTorch3D Camera Frame:
   - +X: left (flipped from OpenGL!)
   - +Y: up
   - +Z: forward
   - Conversion: pytorch3d_to_opengl_rotation() etc.

TRANSFORM CONVENTION
====================

Column-vector convention is used throughout:
    X' = R @ (s * X) + t

Where:
    - X: original point (3,) or points (N, 3)
    - R: rotation matrix (3, 3)
    - s: scale factor (scalar or (3,) for anisotropic)
    - t: translation vector (3,)
    - X': transformed point

For batched row-major points (N, 3), this is computed as:
    X' = (X * s) @ R.T + t

PIPELINE FLOW (ALL IN MoGe/OpenCV FRAME)
========================================

1. MoGe outputs point cloud in OpenCV frame (+X right, +Y down, +Z forward)
2. Scene points stay in MoGe/OpenCV frame (NO conversion)
3. Meshes are in their canonical object frame (centered at origin)
4. render_compare provides initial rotation R in MoGe/OpenCV camera frame
5. pose_optimizer refines R, t, s to align mesh with scene points
6. Final transform: mesh_cam = R @ (s * mesh_obj) + t
7. All outputs are in MoGe/OpenCV camera frame
"""

import numpy as np
from typing import Union, Tuple

# Transformation matrices as module-level constants
_OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
_OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0]).astype(np.float32)  # Same matrix (involutory)

_PYTORCH3D_TO_OPENGL = np.diag([-1.0, 1.0, -1.0]).astype(np.float32)
_OPENGL_TO_PYTORCH3D = np.diag([-1.0, 1.0, -1.0]).astype(np.float32)  # Same matrix (involutory)

# Y-flip matrix for converting between Y-up and Y-down conventions
_Y_FLIP = np.diag([1.0, -1.0, 1.0]).astype(np.float32)


def flip_y_axis(points: np.ndarray) -> np.ndarray:
    """
    Flip Y axis of points. Converts between Y-up and Y-down conventions.
    
    Most mesh generators (Tripo3D, TRELLIS, Hunyuan) output meshes in Y-up convention,
    while MoGe/OpenCV uses Y-down. This function converts between them.
    
    Conversion:
        Y-up (mesh):     +X right, +Y up,   +Z varies
        Y-down (MoGe):   +X right, +Y down, +Z forward
        
        [x']   [1   0  0] [x]
        [y'] = [0  -1  0] [y]
        [z']   [0   0  1] [z]
    
    Args:
        points: Points to flip. Shape (N, 3) or (H, W, 3)
        
    Returns:
        Points with Y axis flipped, same shape as input
        
    Example:
        >>> mesh_points_yup = mesh.vertices  # Y-up from mesh generator
        >>> mesh_points_ydown = flip_y_axis(mesh_points_yup)  # Y-down for MoGe
    """
    if points.size == 0:
        return points.copy()
    
    original_shape = points.shape
    points_flat = points.reshape(-1, 3)
    
    result = points_flat.copy()
    result[:, 1] = -result[:, 1]  # Flip Y
    
    return result.reshape(original_shape)


def flip_y_normals(normals: np.ndarray) -> np.ndarray:
    """
    Flip Y component of normal vectors.
    
    When flipping Y axis of points, the normals also need their Y component flipped.
    
    Args:
        normals: Normal vectors. Shape (N, 3) or (H, W, 3)
        
    Returns:
        Normals with Y component flipped, same shape as input
    """
    return flip_y_axis(normals)  # Same operation


def opengl_to_opencv(points: np.ndarray) -> np.ndarray:
    """
    Convert points from OpenGL/Blender convention to MoGe/OpenCV convention.
    
    This is the CORRECT conversion for meshes from Tripo3D, TRELLIS, Hunyuan, etc.
    These mesh generators output in OpenGL/Blender convention (Y-up, -Z forward),
    and this function converts to MoGe/OpenCV (Y-down, +Z forward).
    
    This is a 180° rotation around the X axis.
    
    Conversion:
        OpenGL/Blender: +X right, +Y up,   -Z forward (camera looks down -Z)
        MoGe/OpenCV:    +X right, +Y down, +Z forward (camera looks down +Z)
        
        [x']   [1    0   0] [x]
        [y'] = [0   -1   0] [y]
        [z']   [0    0  -1] [z]
        
    This flips both Y and Z (180° rotation around X axis).
    
    Args:
        points: Points in OpenGL/Blender convention. Shape (N, 3) or (H, W, 3)
        
    Returns:
        Points in MoGe/OpenCV convention, same shape as input
        
    Example:
        >>> mesh_vertices_opengl = mesh.vertices  # From mesh generator (Y-up, -Z forward)
        >>> mesh_vertices_opencv = opengl_to_opencv(mesh_vertices_opengl)  # For MoGe
    """
    if points.size == 0:
        return points.copy()
    
    original_shape = points.shape
    points_flat = points.reshape(-1, 3)
    
    # Apply conversion: flip Y and Z (180° rotation around X axis)
    result = points_flat.copy()
    result[:, 1] = -result[:, 1]  # Y: up -> down
    result[:, 2] = -result[:, 2]  # Z: -forward -> +forward
    
    return result.reshape(original_shape)


def opencv_to_opengl(points: np.ndarray) -> np.ndarray:
    """
    Convert points from MoGe/OpenCV convention to OpenGL/Blender convention.
    
    Inverse of opengl_to_opencv(). The conversion is its own inverse (involutory).
    
    Args:
        points: Points in MoGe/OpenCV convention. Shape (N, 3) or (H, W, 3)
        
    Returns:
        Points in OpenGL/Blender convention, same shape as input
    """
    # The conversion matrix is its own inverse (involutory)
    return opengl_to_opencv(points)


def opengl_to_opencv_normals(normals: np.ndarray) -> np.ndarray:
    """
    Convert normals from OpenGL/Blender convention to MoGe/OpenCV convention.
    
    When converting mesh coordinates, normals also need the same transformation.
    
    Args:
        normals: Normal vectors in OpenGL/Blender convention. Shape (N, 3) or (H, W, 3)
        
    Returns:
        Normals in MoGe/OpenCV convention, same shape as input
    """
    return opengl_to_opencv(normals)


def scene_to_opengl(points: np.ndarray) -> np.ndarray:
    """
    Convert scene points from MoGe/OpenCV camera frame to OpenGL camera frame.
    
    This is THE canonical conversion function for depth estimation output.
    Call this ONCE when extracting scene points, before pose optimization.
    
    Conversion:
        OpenCV: +X right, +Y down, +Z forward
        OpenGL: +X right, +Y up, -Z forward
        
        [x_gl]   [1   0   0] [x_cv]
        [y_gl] = [0  -1   0] [y_cv]
        [z_gl]   [0   0  -1] [z_cv]
    
    Args:
        points: Points in OpenCV/MoGe frame. Shape (N, 3) or (H, W, 3)
        
    Returns:
        Points in OpenGL camera frame, same shape as input
        
    Example:
        >>> scene_points_cv = depth_estimation.point_cloud  # MoGe output
        >>> scene_points_gl = scene_to_opengl(scene_points_cv)
        >>> # Now use scene_points_gl in pose optimization
    """
    if points.size == 0:
        return points.copy()
    
    original_shape = points.shape
    points_flat = points.reshape(-1, 3)
    
    # Apply conversion: flip Y and Z
    result = points_flat.copy()
    result[:, 1] = -result[:, 1]  # Y: down -> up
    result[:, 2] = -result[:, 2]  # Z: forward -> backward
    
    return result.reshape(original_shape)


def opengl_to_scene(points: np.ndarray) -> np.ndarray:
    """
    Inverse of scene_to_opengl: convert from OpenGL to OpenCV/MoGe frame.
    
    Useful for reprojecting posed meshes back to image coordinates.
    
    Args:
        points: Points in OpenGL camera frame. Shape (N, 3) or (H, W, 3)
        
    Returns:
        Points in OpenCV/MoGe frame, same shape as input
    """
    # The conversion matrix is its own inverse (involutory)
    return scene_to_opengl(points)


def pytorch3d_to_opengl_rotation(R_pytorch3d: np.ndarray) -> np.ndarray:
    """
    Convert a rotation matrix from PyTorch3D camera frame to OpenGL camera frame.
    
    Given R_p3d where X_cam_p3d = R_p3d @ X_obj,
    returns R_gl where X_cam_gl = R_gl @ X_obj.
    
    Conversion: R_gl = C @ R_p3d where C = diag([-1, 1, -1])
    
    Args:
        R_pytorch3d: Rotation matrix (3, 3) in PyTorch3D convention
        
    Returns:
        Rotation matrix (3, 3) in OpenGL convention
    """
    return _PYTORCH3D_TO_OPENGL @ R_pytorch3d


def opengl_to_pytorch3d_rotation(R_opengl: np.ndarray) -> np.ndarray:
    """
    Convert a rotation matrix from OpenGL camera frame to PyTorch3D camera frame.
    
    Args:
        R_opengl: Rotation matrix (3, 3) in OpenGL convention
        
    Returns:
        Rotation matrix (3, 3) in PyTorch3D convention
    """
    return _OPENGL_TO_PYTORCH3D @ R_opengl


def apply_transform(points: np.ndarray, 
                    rotation: np.ndarray, 
                    translation: np.ndarray,
                    scale: Union[float, np.ndarray] = 1.0) -> np.ndarray:
    """
    Apply transformation to points using column-vector convention.
    
    Transform: X' = R @ (s * X) + t
    
    For row-major points (N, 3): X' = (X * s) @ R.T + t
    
    Args:
        points: Points to transform (N, 3)
        rotation: Rotation matrix (3, 3)
        translation: Translation vector (3,)
        scale: Scale factor (scalar) or per-axis scale (3,)
        
    Returns:
        Transformed points (N, 3)
    """
    # Apply scale
    if np.isscalar(scale):
        scaled = points * scale
    else:
        scaled = points * np.asarray(scale)
    
    # Apply rotation (column-vector: R @ x, for row-major: x @ R.T)
    rotated = scaled @ rotation.T
    
    # Apply translation
    transformed = rotated + translation
    
    return transformed


def build_transform_matrix(rotation: np.ndarray,
                           translation: np.ndarray,
                           scale: Union[float, np.ndarray] = 1.0) -> np.ndarray:
    """
    Build 4x4 homogeneous transformation matrix.
    
    For column-vector convention: X' = M @ [X; 1] where
    M = [R @ diag(s), t; 0, 1]
    
    This encodes: X' = R @ (s * X) + t
    
    Args:
        rotation: Rotation matrix (3, 3)
        translation: Translation vector (3,)
        scale: Scale factor (scalar) or per-axis scale (3,)
        
    Returns:
        4x4 transformation matrix
    """
    transform = np.eye(4)
    
    # Build scaled rotation: R @ diag(s)
    if np.isscalar(scale):
        transform[:3, :3] = rotation * scale
    else:
        transform[:3, :3] = rotation @ np.diag(np.asarray(scale))
    
    transform[:3, 3] = translation
    
    return transform


def decompose_transform_matrix(transform: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decompose 4x4 transformation matrix into rotation, translation, and scale.
    
    Assumes transform encodes: X' = R @ (s * X) + t
    as M = [R @ diag(s), t; 0, 1]
    
    Args:
        transform: 4x4 transformation matrix
        
    Returns:
        (rotation, translation, scale) where:
            rotation: (3, 3) orthonormal rotation matrix
            translation: (3,) translation vector
            scale: (3,) per-axis scale factors
    """
    # Extract translation
    translation = transform[:3, 3].copy()
    
    # Extract scaled rotation
    scaled_rotation = transform[:3, :3].copy()
    
    # Decompose scaled_rotation = R @ diag(s) using SVD
    # ||column_i|| gives scale_i if R is orthonormal
    scale = np.linalg.norm(scaled_rotation, axis=0)
    
    # Handle zero scale
    scale = np.maximum(scale, 1e-8)
    
    # Extract rotation by removing scale
    rotation = scaled_rotation / scale
    
    # Ensure proper rotation (det = 1)
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] = -rotation[:, 0]
        scale[0] = -scale[0]
    
    return rotation, translation, scale


def verify_moge_frame(points: np.ndarray, name: str = "points") -> bool:
    """
    Verify that points are in MoGe/OpenCV camera frame (objects should have positive Z).
    
    In MoGe/OpenCV frame:
        - +X: right, +Y: down, +Z: forward (into scene)
        - Objects in front of camera have POSITIVE Z values
    
    Args:
        points: Points to verify (N, 3)
        name: Name for logging
        
    Returns:
        True if points appear to be in MoGe/OpenCV frame
    """
    if points.size == 0:
        print(f"Warning: {name} is empty")
        return True
    
    z_values = points.reshape(-1, 3)[:, 2]
    valid_z = z_values[~np.isnan(z_values) & ~np.isinf(z_values) & (z_values != 0)]
    
    if len(valid_z) == 0:
        print(f"Warning: {name} has no valid Z values")
        return True
    
    z_min, z_max, z_mean = valid_z.min(), valid_z.max(), valid_z.mean()
    
    # In MoGe/OpenCV camera frame, objects in front of camera have positive Z
    is_moge = z_min > 0
    
    print(f"[Frame Check] {name}: Z range [{z_min:.3f}, {z_max:.3f}], mean {z_mean:.3f}")
    if is_moge:
        print(f"  ✓ All Z positive - consistent with MoGe/OpenCV frame")
    else:
        print(f"  ⚠ Some Z negative - may not be in MoGe/OpenCV frame!")
    
    return is_moge


def verify_opengl_frame(points: np.ndarray, name: str = "points") -> bool:
    """
    Verify that points are in OpenGL camera frame (objects should have negative Z).
    
    NOTE: The CAST pipeline now uses MoGe/OpenCV frame throughout. 
    Use verify_moge_frame() instead for standard pipeline verification.
    
    Args:
        points: Points to verify (N, 3)
        name: Name for logging
        
    Returns:
        True if points appear to be in OpenGL frame
    """
    if points.size == 0:
        print(f"Warning: {name} is empty")
        return True
    
    z_values = points.reshape(-1, 3)[:, 2]
    valid_z = z_values[~np.isnan(z_values) & ~np.isinf(z_values) & (z_values != 0)]
    
    if len(valid_z) == 0:
        print(f"Warning: {name} has no valid Z values")
        return True
    
    z_min, z_max, z_mean = valid_z.min(), valid_z.max(), valid_z.mean()
    
    # In OpenGL camera frame, objects in front of camera have negative Z
    is_opengl = z_max < 0
    
    print(f"[Frame Check] {name}: Z range [{z_min:.3f}, {z_max:.3f}], mean {z_mean:.3f}")
    if is_opengl:
        print(f"  ✓ All Z negative - consistent with OpenGL frame")
    else:
        print(f"  ⚠ Some Z positive - may not be in OpenGL frame!")
    
    return is_opengl


# Convenience aliases
opencv_to_opengl = scene_to_opengl
moge_to_opengl = scene_to_opengl
