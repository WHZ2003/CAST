"""
PyTorch-based Pose Optimization Module

This module provides differentiable pose optimization using chamfer distance
with support for RGB colors and 6D rotation representation.

=============================================================================
COORDINATE CONVENTION (CRITICAL - READ BEFORE MODIFYING)
=============================================================================

This module uses the COLUMN-VECTOR convention consistently:

    X' = R @ (s * X) + t

where:
    - X is a point in the source/object frame (3,) column vector
    - R is a 3x3 rotation matrix (object-to-camera)
    - s is scale factor(s) - scalar or (3,) vector for per-axis scaling
    - t is translation (3,) in the target/camera frame
    - X' is the transformed point in the target/camera frame

For BATCHED points stored as (N, 3) row-major arrays, this becomes:

    X' = (X * s) @ R.T + t

where X is (N, 3), and R.T is applied on the right.

FRAME DEFINITIONS:
- Source frame: Object's local coordinate system (mesh coordinates)
- Target frame: Camera coordinate system (MoGe/OpenCV convention: X-right, Y-down, Z-forward)

MoGe/OpenCV Coordinate System:
    +X: right
    +Y: down
    +Z: forward (camera looks along +Z)

The rotation R returned by render_compare.get_rotation_from_index is the
object-to-camera rotation in MoGe/OpenCV camera coords, compatible with this module.

SCALE APPLICATION:
Scale is applied in the object's LOCAL frame BEFORE rotation:
    X' = R @ diag(s) @ X + t  (column-vector)
    X' = (X * s) @ R.T + t    (row-major batched)

The 4x4 transformation matrix stores:
    M[:3, :3] = R @ diag(s)   (scaled rotation)
    M[:3, 3]  = t             (translation)
    M[3, :]   = [0, 0, 0, 1]
=============================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
import json

try:
    from pytorch3d.loss import chamfer_distance as p3d_chamfer
except Exception:
    p3d_chamfer = None
from typing import Optional, Tuple, Dict, Any


# =============================================================================
# TRANSFORM UTILITY FUNCTIONS (Single Source of Truth)
# =============================================================================

def apply_transform_batch(points: np.ndarray, R: np.ndarray, t: np.ndarray, 
                          s: np.ndarray) -> np.ndarray:
    """
    Apply transformation to batched points using column-vector convention.
    
    Args:
        points: (N, 3) array of points in source frame
        R: (3, 3) rotation matrix (source-to-target)
        t: (3,) translation vector in target frame
        s: scalar or (3,) scale factors (applied in source frame)
    
    Returns:
        (N, 3) transformed points in target frame
        
    Convention: X' = R @ (s * X) + t  =>  X' = (X * s) @ R.T + t (row-major)
    """
    s = np.atleast_1d(s)
    if s.size == 1:
        s = np.full(3, s[0])
    scaled_points = points * s  # (N, 3) * (3,) broadcasts
    rotated_points = scaled_points @ R.T  # (N, 3) @ (3, 3) -> (N, 3)
    return rotated_points + t


def apply_transform_single(point: np.ndarray, R: np.ndarray, t: np.ndarray,
                           s: np.ndarray) -> np.ndarray:
    """
    Apply transformation to a single point using column-vector convention.
    
    Args:
        point: (3,) point in source frame
        R: (3, 3) rotation matrix
        t: (3,) translation
        s: scalar or (3,) scale
    
    Returns:
        (3,) transformed point
    """
    s = np.atleast_1d(s)
    if s.size == 1:
        s = np.full(3, s[0])
    return R @ (s * point) + t


def invert_transform(R: np.ndarray, t: np.ndarray, s: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the inverse transformation.
    
    Given X' = R @ (s * X) + t, compute R_inv, t_inv, s_inv such that:
        X = R_inv @ (s_inv * X') + t_inv
    
    Args:
        R: (3, 3) rotation matrix
        t: (3,) translation
        s: (3,) or scalar scale
    
    Returns:
        (R_inv, t_inv, s_inv) tuple
    """
    s = np.atleast_1d(s)
    if s.size == 1:
        s = np.full(3, s[0])
    
    R_inv = R.T
    s_inv = 1.0 / (s + 1e-8)
    # X = R.T @ (X' - t) / s = R.T @ (1/s) @ (X' - t)
    # But we want: X = R_inv @ (s_inv * X') + t_inv
    # So: X = R.T @ (X'/s - t/s) = R.T @ (X'/s) - R.T @ (t/s)
    # Therefore: t_inv = -R.T @ (t / s) = -R.T @ (t * s_inv)
    t_inv = -R_inv @ (t * s_inv)
    
    return R_inv, t_inv, s_inv


def compose_transforms(R1: np.ndarray, t1: np.ndarray, s1: np.ndarray,
                       R2: np.ndarray, t2: np.ndarray, s2: np.ndarray
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compose two transformations: T2 @ T1.
    
    Given T1: X' = R1 @ (s1 * X) + t1
    and   T2: X'' = R2 @ (s2 * X') + t2
    
    Compute T_combined: X'' = R_c @ (s_c * X) + t_c
    
    Note: Scale composition with rotation is complex. This assumes
    uniform scale or that scales are applied independently.
    
    Returns:
        (R_combined, t_combined, s_combined)
    """
    s1 = np.atleast_1d(s1)
    s2 = np.atleast_1d(s2)
    if s1.size == 1:
        s1 = np.full(3, s1[0])
    if s2.size == 1:
        s2 = np.full(3, s2[0])
    
    # X'' = R2 @ (s2 * (R1 @ (s1 * X) + t1)) + t2
    #     = R2 @ (s2 * R1 @ (s1 * X) + s2 * t1) + t2
    #     = R2 @ s2 @ R1 @ s1 @ X + R2 @ (s2 * t1) + t2
    # For uniform scale: s_c = s1 * s2, R_c = R2 @ R1
    # For non-uniform scale: this is approximate
    
    R_c = R2 @ R1
    s_c = s1 * s2  # Element-wise (approximate for non-uniform)
    t_c = R2 @ (s2 * t1) + t2
    
    return R_c, t_c, s_c


def check_rotation_valid(R: np.ndarray, tol: float = 1e-4) -> Dict[str, float]:
    """
    Check if R is a valid rotation matrix.
    
    Returns dict with:
        - det: determinant (should be +1)
        - ortho_error: ||R.T @ R - I||_F (should be ~0)
        - is_valid: bool
    """
    det = np.linalg.det(R)
    ortho_error = np.linalg.norm(R.T @ R - np.eye(3), 'fro')
    return {
        'det': float(det),
        'ortho_error': float(ortho_error),
        'is_valid': abs(det - 1.0) < tol and ortho_error < tol
    }

def print_pointcloud_stats(name, pts, max_print=5):
    print(f"\n[{name}]")
    print(f"  shape: {pts.shape}")
    print(f"  mean : {pts.mean(axis=0)}")
    print(f"  min  : {pts.min(axis=0)}")
    print(f"  max  : {pts.max(axis=0)}")
    print(f"  range: {pts.max(axis=0) - pts.min(axis=0)}")
    print(f"  sample points:\n{pts[:max_print]}")


class PyTorchPoseOptimizer(nn.Module):
    """PyTorch-based pose optimization using chamfer distance and 6D rotation representation"""
    
    def __init__(self, device: str = "auto"):
        super().__init__()
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        # Load predefined rotation matrices (robust to working directory).
        rot_path = (Path(__file__).resolve().parents[2] / "assets" / "init_rot_matrices.npy")
        if not rot_path.exists():
            # Fallback to historical relative path
            rot_path = (Path("./assets/init_rot_matrices.npy").resolve())
        self.rot_matrices = torch.from_numpy(np.load(str(rot_path))).float().to(self.device)
        print(f"PyTorch pose optimizer using device: {self.device}")
    
    def chamfer_distance_3d(self, source_points: torch.Tensor, target_points: torch.Tensor,
                           source_normals: Optional[torch.Tensor] = None, target_normals: Optional[torch.Tensor] = None, 
                           source_colors: Optional[torch.Tensor] = None, 
                           target_colors: Optional[torch.Tensor] = None,
                           forward_weight: float = 0.5, backward_weight: float = 0.5, 
                           normal_weight: float = 0.1) -> torch.Tensor:
        """
        Compute bi-directional chamfer distance between two point clouds with optional RGB colors
        Notice that here source is the mesh and target is the scene 
        forward weight constrain that each point in the mesh should have a good support in the scene, here it should be smaller 
        
        Args:
            source_points: Source point cloud (N, 3)
            target_points: Target point cloud (M, 3)
            source_normals: Source normals (N, 3), optional
            target_normals: Target normals (M, 3), optional
            source_colors: Source colors (N, 3), optional
            target_colors: Target colors (M, 3), optional
            forward_weight: Weight for forward direction (source to target)
            backward_weight: Weight for backward direction (target to source)
            
        Returns:
            Chamfer distance loss
        """
        if (source_normals is not None and source_colors is not None):
            # according to pytorch3d, it's not allowed to use both in optimization
            # thus we clearup the colors 
            source_colors = None 
            target_colors = None 

        if source_colors is not None and target_colors is not None:
            source = torch.cat([source_points, source_colors], dim=1)
            target = torch.cat([target_points, target_colors], dim=1)
        else:
            source = source_points 
            target = target_points

        source = source[None]
        target = target[None]
        if source_normals is not None and target_normals is not None:
            source_normals = source_normals[None]
            target_normals = target_normals[None]

        if p3d_chamfer is not None:
            losses, loss_normals = p3d_chamfer(
                source,
                target,
                x_normals=source_normals,
                y_normals=target_normals,
                norm=1,
                batch_reduction=None,
                point_reduction=None,
            )
            loss_s2t, loss_t2s = losses
            weighted_loss = forward_weight * loss_s2t.mean() + backward_weight * loss_t2s.mean()
            if loss_normals is not None:
                weighted_loss += sum([normal_weight * loss_val.mean() for loss_val in loss_normals])
            return weighted_loss

        # Torch-only fallback (no normals support): use torch.cdist.
        # source/target are shaped (1, N, D) and (1, M, D)
        dist = torch.cdist(source, target, p=2)
        loss_s2t = dist.min(dim=2).values  # (1, N)
        loss_t2s = dist.min(dim=1).values  # (1, M)
        return forward_weight * loss_s2t.mean() + backward_weight * loss_t2s.mean()

    def rotation_6d_to_matrix(self, rotation_6d: torch.Tensor) -> torch.Tensor:
        """
        Convert 6D rotation representation to rotation matrix
        Based on "On the Continuity of Rotation Representations in Neural Networks"
        
        Args:
            rotation_6d: 6D rotation representation (6,)
            
        Returns:
            Rotation matrix (3, 3)
        """
        # Reshape to two 3D vectors
        a1 = rotation_6d[:3]
        a2 = rotation_6d[3:]
        
        eps = 1e-8
        # Normalize first vector
        b1 = a1 / (torch.norm(a1, dim=0, keepdim=True) + eps)
        
        # Gram-Schmidt orthogonalization
        b2 = a2 - torch.sum(b1 * a2, dim=0, keepdim=True) * b1
        b2 = b2 / (torch.norm(b2, dim=0, keepdim=True) + eps)
        
        # Cross product for third vector
        b3 = torch.cross(b1, b2, dim=0)
        
        # Stack to form rotation matrix
        rotation_matrix = torch.stack([b1, b2, b3], dim=1)
        
        return rotation_matrix
    
    def matrix_to_rotation_6d(self, rotation_matrix: torch.Tensor) -> torch.Tensor:
        """
        Convert rotation matrix to 6D rotation representation
        
        Args:
            rotation_matrix: Rotation matrix (3, 3)
            
        Returns:
            6D rotation representation (6,)
        """
        # Take first two columns of rotation matrix
        # Transpose to get column-major order: [col1_all, col2_all]
        rotation_6d = rotation_matrix[:, :2].T.reshape(-1)
        return rotation_6d

    
    def sample_random_rotation(self) -> torch.Tensor:
        """
        Sample a uniform random rotation matrix using quaternion method
        Based on Shoemake's algorithm for uniform random rotations in SO(3)
        
        Returns:
            Random rotation matrix (3, 3)
        """
        # Sample 3 uniform random numbers
        u1 = torch.rand(1, device=self.device).item()
        u2 = torch.rand(1, device=self.device).item()
        u3 = torch.rand(1, device=self.device).item()
        
        # Convert to uniform quaternion
        q0 = np.sqrt(1 - u1) * np.sin(2 * np.pi * u2)
        q1 = np.sqrt(1 - u1) * np.cos(2 * np.pi * u2)
        q2 = np.sqrt(u1) * np.sin(2 * np.pi * u3)
        q3 = np.sqrt(u1) * np.cos(2 * np.pi * u3)
        
        # Convert quaternion to rotation matrix
        rotation_matrix = np.array([
            [1 - 2*(q2**2 + q3**2), 2*(q1*q2 - q0*q3), 2*(q1*q3 + q0*q2)],
            [2*(q1*q2 + q0*q3), 1 - 2*(q1**2 + q3**2), 2*(q2*q3 - q0*q1)],
            [2*(q1*q3 - q0*q2), 2*(q2*q3 + q0*q1), 1 - 2*(q1**2 + q2**2)]
        ])
        
        return torch.tensor(rotation_matrix, dtype=torch.float32, device=self.device)
    
    def apply_transformation(self, points: torch.Tensor, translation: torch.Tensor, 
                           rotation_matrix: torch.Tensor, scale: torch.Tensor, normals: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply transformation (rotation, scale, translation) to points using COLUMN-VECTOR convention:
            X' = R @ (scale * X) + t
        which is equivalent to:
            X' = (R @ diag(scale)) @ X + t
        
        For row-major point arrays (N, 3), this becomes:
            X' = (X * scale) @ R.T + t
        
        Args:
            points: Input points (N, 3)
            translation: Translation vector (3,)
            rotation_matrix: Rotation matrix (3, 3)
            scale: Scale factors (3,) or scalar
            normals: Normal vectors (N, 3), optional
            
        Returns:
            Transformed points (N, 3)
            Transformed normals (N, 3), optional
        """
        # Apply scale first (in object's local frame)
        if scale.dim() == 0:  # scalar
            scaled_points = points * scale
        else:  # vector scale (per-axis)
            scaled_points = points * scale.unsqueeze(0)
        
        # Apply rotation: for column-vector convention X' = R @ X,
        # with row-major points (N,3), we compute X' = X @ R.T (column-vector convention: X' = R @ X, implemented as X @ R.T for row-major)
        rotated_points = torch.matmul(scaled_points, rotation_matrix.T)
        rotated_normals = torch.matmul(normals, rotation_matrix.T) if normals is not None else None
        
        # Apply translation (in camera/world frame)
        transformed_points = rotated_points + translation.unsqueeze(0)

        return transformed_points, rotated_normals
    
    def optimize_pose(self, source_points: torch.Tensor, target_points: torch.Tensor,
                      source_normals: Optional[torch.Tensor] = None, target_normals: Optional[torch.Tensor] = None,
                     source_colors: Optional[torch.Tensor] = None, 
                     target_colors: Optional[torch.Tensor] = None,
                     initial_translation: Optional[torch.Tensor] = None,
                     initial_rotation: Optional[torch.Tensor] = None,
                     initial_scale: Optional[torch.Tensor] = None,
                     xyz_weight: float = 1.0, color_weight: float = 0.1,
                     forward_weight: float = 1.0, backward_weight: float = 1.0, rot_reg_weight: float = 1e-4, 
                     learning_rate: float = 0.001, num_iterations: int = 2500,
                     fix_rotation: bool = False,
                     verbose: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Optimize pose parameters using chamfer distance with 6D rotation representation
        
        Args:
            source_points: Source point cloud (N, 3)
            target_points: Target point cloud (M, 3)
            source_normals: Source normals (N, 3), optional
            target_normals: Target normals (M, 3), optional
            source_colors: Source colors (N, 3), optional
            target_colors: Target colors (M, 3), optional
            initial_translation: Initial translation (3,), optional
            initial_rotation: Initial rotation matrix (3, 3), optional
            initial_scale: Initial scale (3,) or scalar, optional
            xyz_weight: Weight for XYZ distance component
            color_weight: Weight for RGB color component
            forward_weight: Weight for forward direction
            backward_weight: Weight for backward direction
            rot_reg_weight: Weight for rotation regularization loss
            learning_rate: Learning rate for optimization
            num_iterations: Number of optimization iterations
            fix_rotation: If True, keep rotation fixed during optimization
            verbose: Whether to print progress
            
        Returns:
            Tuple of (optimized_translation, optimized_rotation_matrix, optimized_scale, final_loss)
        """
        # =====================================================================
        # ROBUST INITIALIZATION: Scale, Rotation, then Translation (centroid-based)
        # This is CRITICAL to avoid global shift issues.
        # =====================================================================
        
        eps = 1e-6

        
        
        # Step 1: Initialize scale from point cloud extents if not provided
        if initial_scale is None:
            # Compute robust scale ratio using median distance to centroid
            source_centroid = source_points.mean(dim=0)
            target_centroid = target_points.mean(dim=0)
            source_dists = torch.norm(source_points - source_centroid, dim=1)
            target_dists = torch.norm(target_points - target_centroid, dim=1)
            source_median = torch.median(source_dists)
            target_median = torch.median(target_dists)
            
            # Scale ratio: how much to scale source to match target
            init_s = float((target_median / (source_median + eps)).item())
            # Clamp to sane range
            init_s = max(0.05, min(20.0, init_s))
        else:
            if initial_scale.dim() == 0:
                init_s = float(initial_scale.item())
            else:
                init_s = float(initial_scale.reshape(-1)[0].item())
        init_s = max(init_s, eps)
        log_scale = torch.tensor(np.log(init_s), device=self.device, requires_grad=True)
        
        # Step 2: Initialize 6D rotation parameter
        if initial_rotation is None:
            # Initialize as identity rotation in 6D representation
            rotation_6d = torch.tensor([1., 0., 0., 0., 1., 0.], device=self.device, requires_grad=True)
            current_rotation = torch.eye(3, device=self.device)
        else:
            rotation_6d = self.matrix_to_rotation_6d(initial_rotation).requires_grad_(not fix_rotation)
            current_rotation = initial_rotation.clone()
        
        # Step 3: Initialize translation using CENTROID ALIGNMENT
        # This is the key fix for global shift!
        # Transform source centroid with current rotation and scale, then align to target centroid
        # Convention: X' = R @ (s * X) + t  =>  t = X'_centroid - R @ (s * X_centroid)
        if initial_translation is None:
            source_centroid = source_points.mean(dim=0)
            target_centroid = target_points.mean(dim=0)
            
            # Apply current rotation and scale to source centroid
            # Using column-vector convention: R @ (s * c)
            scaled_source_centroid = source_centroid * init_s
            rotated_source_centroid = torch.matmul(current_rotation, scaled_source_centroid)
            
            # Translation to align centroids: t = target_centroid - R @ (s * source_centroid)
            init_translation = target_centroid - rotated_source_centroid
            translation = init_translation.clone().detach().requires_grad_(True)
            
            # Verification: after applying transform, source centroid should match target centroid
            if verbose:
                verify_centroid = rotated_source_centroid + init_translation
                centroid_init_error = torch.norm(verify_centroid - target_centroid).item()
                print(f"  [INIT] Centroid alignment verification error: {centroid_init_error:.6f}")
                if centroid_init_error > 1e-4:
                    print(f"  WARNING: Centroid init error is high! Check convention consistency.")
        else:
            translation = initial_translation.clone().detach().requires_grad_(True)
        
        # Setup optimizer - only include rotation if not fixed
        params = [translation, log_scale]
        if not fix_rotation:
            params.append(rotation_6d)
        optimizer = optim.Adam(params, lr=learning_rate, betas=(0.9, 0.999), eps=1e-8)
        # add learning rate decay here
        
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
        
        best_loss = float('inf')
        best_translation = translation.clone()
        best_rotation_6d = rotation_6d.clone()
        best_scale = torch.exp(log_scale).clone()
        
        if verbose:
            print(f"  Starting optimization with {num_iterations} iterations, from rotation 6d {rotation_6d.detach().cpu().numpy()}...")
        
        for iteration in range(num_iterations):
            optimizer.zero_grad()
            
            # Convert 6D rotation to rotation matrix
            rotation_matrix = self.rotation_6d_to_matrix(rotation_6d)

            scale = torch.exp(log_scale) + eps
            
            # Transform source points
            transformed_source, transformed_source_normals = self.apply_transformation(source_points, translation, rotation_matrix, scale, normals=source_normals)
            
            # Compute chamfer distance
            loss_chamfer = self.chamfer_distance_3d(
                transformed_source, target_points,
                transformed_source_normals, target_normals,
                source_colors, target_colors,
                forward_weight, backward_weight
            )
            # Rotation regularization (optional): do NOT pull towards identity.
            # If an initial rotation is provided, gently regularize towards it; otherwise disable.
            if rot_reg_weight > 0 and initial_rotation is not None:
                loss_rot_reg = torch.norm(rotation_matrix - initial_rotation, p=2) * rot_reg_weight
            else:
                loss_rot_reg = rotation_matrix.new_tensor(0.0)
            loss = loss_chamfer + loss_rot_reg
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            
            optimizer.step()
            scheduler.step()
            
            # Track best result
            if loss_chamfer.item() < best_loss:
                best_loss = loss_chamfer.item()
                best_translation = translation.clone().detach()
                best_rotation_6d = rotation_6d.clone().detach()
                best_scale = (torch.exp(log_scale) + eps).clone().detach()

            if torch.isinf(loss_chamfer) or torch.isnan(loss_chamfer) or torch.isinf(loss_rot_reg) \
                or torch.isnan(loss_rot_reg) or torch.isinf(loss) or torch.isnan(loss):
                print(f"  Iter {iteration:4d}/{num_iterations}: Loss is NaN")
                import ipdb; ipdb.set_trace()
            
            # Print progress
            if verbose and (iteration % (num_iterations // 10) == 0 or iteration == num_iterations - 1):
                print(f"    Iter {iteration:4d}/{num_iterations}: Chamfer Loss = {loss_chamfer.item():.4f}, Rotation Reg Loss = {loss_rot_reg.item():.4f}, Total = {loss.item():.4f}", end='\r')
        
        # Convert final 6D rotation to rotation matrix
        final_rotation = self.rotation_6d_to_matrix(best_rotation_6d)
        
        if verbose:
            print(f"  Optimization complete. Best loss: {best_loss:.6f}")
        
        return best_translation, final_rotation, best_scale, best_loss
    
    def register_point_clouds(self, mesh_points: np.ndarray, scene_points: np.ndarray,
                              mesh_normals:Optional[np.ndarray] = None,  scene_normals: Optional[np.ndarray] = None, 
                             mesh_colors: Optional[np.ndarray] = None, scene_colors: Optional[np.ndarray] = None,
                             use_colors: bool = False, xyz_weight: float = 1.0, color_weight: float = 0.1,
                             forward_weight: float = 0.8, backward_weight: float = 1.2, rot_reg_weight: float = 0.001, 
                             learning_rate: float = 0.01, num_iterations: int = 1000,
                             initial_transform: Optional[np.ndarray] = None,
                             downsample_target: int = 15000,
                             num_rotation_samples: int = 4,
                             fix_rotation: bool = False,
                             verbose: bool = True,
                             debug_pose: bool = True,
                             debug_output_dir: Optional[Path] = None) -> Tuple[np.ndarray, float, bool]:
        """
        Register mesh points to scene points using PyTorch optimization
        
        Args:
            mesh_points: Point cloud sampled from mesh (N, 3)
            scene_points: Point cloud from scene (M, 3)
            mesh_normals: Normal vectors for mesh points (N, 3), optional
            scene_normals: Normal vectors for scene points (M, 3), optional
            mesh_colors: RGB colors for mesh points (N, 3), optional
            scene_colors: RGB colors for scene points (M, 3), optional
            use_colors: Whether to include RGB colors in distance calculation
            xyz_weight: Weight for XYZ distance component
            color_weight: Weight for RGB color component
            forward_weight: Weight for forward direction (source to target)
            backward_weight: Weight for backward direction (target to source)
            rot_reg_weight: Weight for rotation regularization loss
            learning_rate: Learning rate for optimization
            num_iterations: Number of optimization iterations
            initial_transform: Initial transformation matrix (4, 4), optional
            downsample_target: Maximum number of points after downsampling
            num_rotation_samples: Number of random rotation samples when initial rotation not provided
            fix_rotation: If True, keep rotation fixed during optimization
            verbose: Whether to print progress
            debug_pose: If True, print detailed debug info about initialization and results
            debug_output_dir: Directory to save debug point cloud files (ply/npz)
            
        Returns:
            Tuple of (transformation_matrix, final_loss, success)
        """

        
        if num_rotation_samples > len(self.rot_matrices):
            raise ValueError(f"Number of rotation samples ({num_rotation_samples}) is greater than the number of predefined rotation matrices ({len(self.rot_matrices)})")
        
        if len(mesh_points) == 0 or len(scene_points) == 0:
            if verbose:
                print("Warning: Empty point clouds for registration")
            return np.eye(4), float('inf'), False
        
        if verbose:
            print(f"Starting PyTorch registration: {len(mesh_points)} mesh → {len(scene_points)} scene points")
        
        # Convert to PyTorch tensors
        source_points = torch.tensor(mesh_points, dtype=torch.float32, device=self.device)
        target_points = torch.tensor(scene_points, dtype=torch.float32, device=self.device)

        source_normals = None
        target_normals = None
        if mesh_normals is not None:
            source_normals = torch.tensor(mesh_normals, dtype=torch.float32, device=self.device)
        if scene_normals is not None:
            target_normals = torch.tensor(scene_normals, dtype=torch.float32, device=self.device)
        
        source_colors = None
        target_colors = None
        if use_colors and scene_colors is not None:
            source_colors = torch.tensor(mesh_colors, dtype=torch.float32, device=self.device)
            target_colors = torch.tensor(scene_colors, dtype=torch.float32, device=self.device)
        
        if downsample_target > 0:
            downsample_source_factor = len(source_points) // downsample_target if len(source_points) > downsample_target else 1
            downsample_target_factor = len(target_points) // downsample_target if len(target_points) > downsample_target else 1
            source_points = source_points[::downsample_source_factor]
            target_points = target_points[::downsample_target_factor]
            if source_normals is not None:
                source_normals = source_normals[::downsample_source_factor]
            if target_normals is not None:
                target_normals = target_normals[::downsample_target_factor]
            if source_colors is not None:
                source_colors = source_colors[::downsample_source_factor]
            if target_colors is not None:
                target_colors = target_colors[::downsample_target_factor]

        # Parse initial transformation if provided
        initial_translation = None
        initial_rotation = None
        initial_scale = None
        
        if initial_transform is not None:
            # Decompose transformation matrix
            translation = initial_transform[:3, 3]
            upper_left = initial_transform[:3, :3]
            
            # SVD decomposition to extract rotation and scale
            U, S, Vt = np.linalg.svd(upper_left)
            rotation_matrix = U @ Vt
            
            # Ensure proper rotation (det = 1)
            if np.linalg.det(rotation_matrix) < 0:
                U[:, -1] *= -1
                rotation_matrix = U @ Vt
            
            scale = S
            # Handle near-zero translation
            if np.linalg.norm(translation) < 1e-9:
                initial_translation = None
            else:
                initial_translation = torch.tensor(translation, dtype=torch.float32, device=self.device)
            # initial_translation = torch.tensor(translation, dtype=torch.float32, device=self.device)
            initial_rotation = torch.tensor(rotation_matrix, dtype=torch.float32, device=self.device)
            initial_scale = torch.tensor(scale, dtype=torch.float32, device=self.device)
        
        # =====================================================================
        # DEBUG_POSE: Print detailed initialization info
        # =====================================================================
        if debug_pose:
            src_centroid = source_points.mean(dim=0).cpu().numpy()
            tgt_centroid = target_points.mean(dim=0).cpu().numpy()
            print("\n" + "="*60)
            print("DEBUG_POSE: Before optimization")
            print("="*60)
            print(f"  Source (mesh) centroid: {src_centroid}")
            print(f"  Target (scene) centroid: {tgt_centroid}")
            print(f"  Initial rotation provided: {initial_rotation is not None}")
            if initial_rotation is not None:
                print(f"  Initial rotation matrix:\n{initial_rotation.cpu().numpy()}")
            print(f"  Initial scale provided: {initial_scale is not None}")
            if initial_scale is not None:
                print(f"  Initial scale: {initial_scale.cpu().numpy()}")
            print(f"  Initial translation provided: {initial_translation is not None}")
            if initial_translation is not None:
                print(f"  Initial translation: {initial_translation.cpu().numpy()}")
            
            # Save raw point clouds for visual inspection
            if debug_output_dir is not None:
                debug_output_dir = Path(debug_output_dir)
                debug_output_dir.mkdir(parents=True, exist_ok=True)
                np.savez(debug_output_dir / "raw_source_points.npz", points=source_points.cpu().numpy())
                np.savez(debug_output_dir / "raw_target_points.npz", points=target_points.cpu().numpy())
                print(f"  Saved raw point clouds to {debug_output_dir}")
        
        try:
            # If initial rotation is not provided, use multi-start optimization with random rotations
            # Skip multi-start if rotation is fixed
            if initial_rotation is None and num_rotation_samples > 0 and not fix_rotation:
                if verbose:
                    print(f"  No initial rotation provided. Sampling {num_rotation_samples} random rotations...")
                
                best_final_loss = float('inf')
                best_final_translation = None
                best_final_rotation = None
                best_final_scale = None
                
                for sample_idx in range(num_rotation_samples + 1):
                    if sample_idx < num_rotation_samples:
                        # Sample random rotation
                        # sampled_rotation = self.sample_random_rotation()
                        sampled_rotation = self.rot_matrices[sample_idx]
                    else:
                        # in this pass we try to mainly fit the chamfer loss 
                        sampled_rotation = None
                        rot_reg_weight = 0.01
                    
                    if verbose:
                        print(f"\n  Optimization attempt {sample_idx + 1}/{num_rotation_samples+1}:")
                    
                    # Optimize pose with this random initial rotation
                    final_translation, final_rotation, final_scale, final_loss = self.optimize_pose(
                        source_points, target_points,
                        source_normals, target_normals,
                        source_colors, target_colors,
                        initial_translation, sampled_rotation, initial_scale,
                        xyz_weight, color_weight,
                        forward_weight, backward_weight, rot_reg_weight,
                        learning_rate, num_iterations,
                        fix_rotation,
                        verbose
                    )
                    
                    # Keep track of best result
                    if final_loss < best_final_loss:
                        best_final_loss = final_loss
                        best_final_translation = final_translation
                        best_final_rotation = final_rotation
                        best_final_scale = final_scale
                        if verbose:
                            print(f"  → New best loss: {best_final_loss:.6f}")
                
                # Use the best result
                final_translation = best_final_translation
                final_rotation = best_final_rotation
                final_scale = best_final_scale
                final_loss = best_final_loss
                
                if verbose:
                    print(f"\n  Multi-start optimization complete. Best loss: {final_loss:.6f}")
            else:
                # Use provided initial rotation (single optimization)
                final_translation, final_rotation, final_scale, final_loss = self.optimize_pose(
                    source_points, target_points,
                    source_normals, target_normals,
                    source_colors, target_colors,
                    initial_translation, initial_rotation, initial_scale,
                    xyz_weight, color_weight,
                    forward_weight, backward_weight, rot_reg_weight,
                    learning_rate, num_iterations,
                    fix_rotation,
                    verbose
                )
            
            # Convert back to numpy and construct transformation matrix
            translation_np = final_translation.cpu().numpy()
            rotation_np = final_rotation.cpu().numpy()
            scale_np = np.asarray(final_scale.detach().cpu().numpy()).reshape(-1)
            
            # Construct transformation matrix in column-vector convention:
            # x' = (R @ diag(scale)) @ x + t
            # where scaled_rotation = R @ diag(scale)
            # For uniform scale (scalar), this is R * s
            # For non-uniform scale (vector), this is R @ diag(scale) = R * scale.reshape(1, 3)
            #   (broadcasting: each column of R is scaled by corresponding scale element)
            transformation = np.eye(4)
            if scale_np.size == 1:
                s = float(scale_np[0])
                # R @ diag([s, s, s]) = R * s
                transformation[:3, :3] = rotation_np * s
            else:
                # R @ diag(scale): column j of result = column j of R * scale[j]
                # In numpy with broadcasting: rotation_np * scale_np.reshape(1, 3)
                transformation[:3, :3] = rotation_np @ np.diag(scale_np)
            transformation[:3, 3] = translation_np
            
            # Calculate success based on loss improvement
            success = final_loss < 0.1  # Threshold can be adjusted
            
            if verbose:
                print(f"Registration complete. Final loss: {final_loss:.6f}")
                # Print debug info about centroids alignment
                src_centroid = source_points.mean(dim=0).cpu().numpy()
                tgt_centroid = target_points.mean(dim=0).cpu().numpy()
                # Apply final transform to source centroid
                final_src_centroid = (rotation_np @ (scale_np * src_centroid)) + translation_np
                centroid_error = np.linalg.norm(final_src_centroid - tgt_centroid)
                print(f"  Source centroid: {src_centroid}")
                print(f"  Target centroid: {tgt_centroid}")
                print(f"  Transformed source centroid: {final_src_centroid}")
                print(f"  Centroid alignment error: {centroid_error:.6f}")
            
            # =====================================================================
            # DEBUG_POSE: Print detailed results and save transformed point clouds
            # =====================================================================
            if debug_pose:
                src_centroid = source_points.mean(dim=0).cpu().numpy()
                tgt_centroid = target_points.mean(dim=0).cpu().numpy()
                final_src_centroid = (rotation_np @ (scale_np * src_centroid)) + translation_np
                centroid_error = np.linalg.norm(final_src_centroid - tgt_centroid)
                
                # Check rotation validity
                rot_check = check_rotation_valid(rotation_np)
                
                print("\n" + "="*60)
                print("DEBUG_POSE: After optimization")
                print("="*60)
                print(f"  Final translation: {translation_np}")
                print(f"  Final scale: {scale_np}")
                print(f"  Final rotation matrix:\n{rotation_np}")
                print(f"  Rotation det: {rot_check['det']:.6f}, ortho_error: {rot_check['ortho_error']:.6f}")
                print(f"  Final centroids alignment error: {centroid_error:.6f}")
                print(f"  Final chamfer loss: {final_loss:.6f}")
                
                # Save transformed point cloud and diagnostics
                if debug_output_dir is not None:
                    debug_output_dir = Path(debug_output_dir)
                    debug_output_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Apply transform to all source points
                    src_pts_np = source_points.cpu().numpy()
                    # x' = R @ (scale * x) + t  =>  (x * s) @ R.T + t for row-major
                    transformed_src_pts = (src_pts_np * scale_np) @ rotation_np.T + translation_np
                    
                    # Save point clouds
                    np.savez(debug_output_dir / "transformed_source_points.npz", 
                             points=transformed_src_pts,
                             raw_source=src_pts_np,
                             target=target_points.cpu().numpy())
                    
                    # Save diagnostics JSON
                    diagnostics = {
                        "frame": "camera_moge",  # MoGe/OpenCV camera coords: X-right, Y-down, Z-forward
                        "convention": "column_vector",  # X' = R @ (s * X) + t
                        "source_centroid": src_centroid.tolist(),
                        "target_centroid": tgt_centroid.tolist(),
                        "transformed_source_centroid": final_src_centroid.tolist(),
                        "centroid_alignment_error": float(centroid_error),
                        "chamfer_loss": float(final_loss),
                        "translation": translation_np.tolist(),
                        "scale": scale_np.tolist(),
                        "rotation_matrix": rotation_np.tolist(),
                        "rotation_det": rot_check['det'],
                        "rotation_ortho_error": rot_check['ortho_error'],
                        "rotation_is_valid": bool(rot_check['is_valid']),
                    }
                    with open(debug_output_dir / "pose_diagnostics.json", 'w') as f:
                        json.dump(diagnostics, f, indent=2)
                    
                    print(f"  Saved point clouds and diagnostics to {debug_output_dir}")
                print("="*60 + "\n")
            
            return transformation, float(final_loss), success
            
        except Exception as e:
            if verbose:
                import traceback
                traceback.print_exc()
                print(f"Error during PyTorch registration: {e}")
            return np.eye(4), float('inf'), False


def create_pose_optimizer(device: str = "auto") -> PyTorchPoseOptimizer:
    """
    Factory function to create a PyTorch pose optimizer
    
    Args:
        device: Device to use ("auto", "cuda", "cpu")
        
    Returns:
        Initialized PyTorchPoseOptimizer
    """
    return PyTorchPoseOptimizer(device=device)