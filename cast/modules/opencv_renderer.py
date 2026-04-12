"""
OpenCV-based Mesh Renderer

This module provides mesh rendering using OpenCV and numpy, compatible with
MoGe V2's coordinate system (OpenCV convention).

Coordinate System (MoGe/OpenCV):
    +X: right
    +Y: down  
    +Z: forward (into scene, camera looks along +Z)

This differs from:
    - OpenGL: +X right, +Y up, -Z forward
    - PyTorch3D: +X left, +Y up, +Z forward
"""

import numpy as np
import cv2
from typing import Tuple, Optional, List
from dataclasses import dataclass
from scipy.spatial.transform import Rotation


@dataclass
class CameraParams:
    """Camera intrinsic and extrinsic parameters"""
    fx: float  # Focal length x
    fy: float  # Focal length y
    cx: float  # Principal point x
    cy: float  # Principal point y
    width: int
    height: int
    R: np.ndarray  # Rotation matrix (3x3) - world to camera
    t: np.ndarray  # Translation vector (3,) - world to camera


class OpenCVMeshRenderer:
    """
    Simple mesh renderer using OpenCV projection and triangle rasterization.
    
    Uses MoGe/OpenCV coordinate convention:
        Camera frame: +X right, +Y down, +Z forward
        
    The renderer:
    1. Projects 3D vertices to 2D using perspective projection
    2. Rasterizes triangles with depth-buffering (painter's algorithm with sorting)
    3. Applies vertex colors with Gouraud shading
    """
    
    def __init__(self, image_size: int = 384, fov_degrees: float = 50.0):
        """
        Initialize the renderer.
        
        Args:
            image_size: Output image size (square)
            fov_degrees: Field of view in degrees
        """
        self.image_size = image_size
        self.fov_degrees = fov_degrees
        
        # Compute focal length from FoV
        # fov = 2 * atan(image_size / (2 * f))
        # f = image_size / (2 * tan(fov/2))
        fov_rad = np.deg2rad(fov_degrees)
        self.focal_length = image_size / (2 * np.tan(fov_rad / 2))
        
        # Principal point at image center
        self.cx = image_size / 2
        self.cy = image_size / 2
        
        # Camera distance for normalized meshes (centered at origin, extent ~2)
        self.camera_distance = 2.4
        
        # Light direction (in camera space, pointing towards object)
        self.light_dir = np.array([0.3, 0.3, 1.0])
        self.light_dir = self.light_dir / np.linalg.norm(self.light_dir)
        
        # Ambient and diffuse lighting
        self.ambient = 0.3
        self.diffuse = 0.7
    
    def create_camera_from_angles(self, elevation: float, azimuth: float, 
                                   roll: float = 0.0) -> CameraParams:
        """
        Create camera parameters from elevation, azimuth, and roll angles.
        
        Uses MoGe/OpenCV coordinate convention where camera looks along +Z.
        
        The camera orbits around the object at the origin:
        - Azimuth: rotation around Y axis (0° = looking from +Z towards origin)
        - Elevation: rotation up/down (0° = horizontal, positive = looking down)
        - Roll: rotation around viewing axis
        
        Args:
            elevation: Elevation angle in degrees (positive = camera above object)
            azimuth: Azimuth angle in degrees (0° = front, 90° = right side)
            roll: Roll angle in degrees (rotation around viewing axis)
            
        Returns:
            CameraParams with rotation and translation
        """
        # Convert to radians
        elev_rad = np.deg2rad(elevation)
        azim_rad = np.deg2rad(azimuth)
        roll_rad = np.deg2rad(roll)
        
        # Camera position on a sphere around the origin
        # In OpenCV coords: +Y is down, so we negate elevation effect on Y
        x = self.camera_distance * np.cos(elev_rad) * np.sin(azim_rad)
        y = -self.camera_distance * np.sin(elev_rad)  # Negative because +Y is down
        z = -self.camera_distance * np.cos(elev_rad) * np.cos(azim_rad)  # Negative to be behind origin looking at +Z
        
        camera_pos = np.array([x, y, z])
        
        # Camera looks at origin
        target = np.array([0.0, 0.0, 0.0])
        
        # Compute camera rotation matrix (world to camera)
        # Forward direction (camera looks along +Z in camera space)
        forward = target - camera_pos
        forward = forward / (np.linalg.norm(forward) + 1e-8)
        
        # Up direction (in world space, we use -Y as up since +Y is down in OpenCV)
        world_up = np.array([0.0, -1.0, 0.0])
        
        # Right direction
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-6:
            # Camera looking straight up or down, use different world_up
            world_up = np.array([0.0, 0.0, 1.0])
            right = np.cross(forward, world_up)
        right = right / (np.linalg.norm(right) + 1e-8)
        
        # Recompute up to be orthogonal
        up = np.cross(right, forward)
        up = up / (np.linalg.norm(up) + 1e-8)
        
        # Build rotation matrix (world to camera)
        # Camera axes in world coordinates: right, -up (since +Y is down), forward
        R_world_to_cam = np.stack([right, -up, forward], axis=0)
        
        # Apply roll rotation around the forward (Z) axis
        if abs(roll) > 1e-6:
            roll_rot = Rotation.from_euler('z', roll_rad).as_matrix()
            R_world_to_cam = roll_rot @ R_world_to_cam
        
        # Translation: camera position in world, transformed to camera space
        t = -R_world_to_cam @ camera_pos
        
        return CameraParams(
            fx=self.focal_length,
            fy=self.focal_length,
            cx=self.cx,
            cy=self.cy,
            width=self.image_size,
            height=self.image_size,
            R=R_world_to_cam,
            t=t
        )
    
    def project_points(self, points_3d: np.ndarray, camera: CameraParams) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project 3D points to 2D image coordinates.
        
        Args:
            points_3d: 3D points in world coordinates (N, 3)
            camera: Camera parameters
            
        Returns:
            Tuple of:
                - 2D points in image coordinates (N, 2)
                - Depths (Z values in camera space) (N,)
        """
        # Transform to camera coordinates
        points_cam = (camera.R @ points_3d.T).T + camera.t
        
        # Extract Z (depth) before projection
        depths = points_cam[:, 2].copy()
        
        # Avoid division by zero
        depths_safe = np.maximum(depths, 1e-6)
        
        # Perspective projection
        x_2d = camera.fx * points_cam[:, 0] / depths_safe + camera.cx
        y_2d = camera.fy * points_cam[:, 1] / depths_safe + camera.cy
        
        points_2d = np.stack([x_2d, y_2d], axis=1)
        
        return points_2d, depths
    
    def compute_face_normals(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """
        Compute face normals.
        
        Args:
            vertices: Vertex positions (V, 3)
            faces: Face indices (F, 3)
            
        Returns:
            Face normals (F, 3)
        """
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        
        # Cross product of two edges
        edge1 = v1 - v0
        edge2 = v2 - v0
        normals = np.cross(edge1, edge2)
        
        # Normalize
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / (norms + 1e-8)
        
        return normals
    
    def compute_vertex_normals(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """
        Compute vertex normals by averaging adjacent face normals.
        
        Args:
            vertices: Vertex positions (V, 3)
            faces: Face indices (F, 3)
            
        Returns:
            Vertex normals (V, 3)
        """
        face_normals = self.compute_face_normals(vertices, faces)
        
        vertex_normals = np.zeros_like(vertices)
        for i, face in enumerate(faces):
            for v_idx in face:
                vertex_normals[v_idx] += face_normals[i]
        
        # Normalize
        norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
        vertex_normals = vertex_normals / (norms + 1e-8)
        
        return vertex_normals
    
    def render(self, vertices: np.ndarray, faces: np.ndarray, 
               colors: Optional[np.ndarray], camera: CameraParams,
               background_color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        """
        Render mesh to image using painter's algorithm with depth sorting.
        
        Args:
            vertices: Vertex positions (V, 3)
            faces: Face indices (F, 3)
            colors: Vertex colors (V, 3) in range [0, 1], or None for gray
            camera: Camera parameters
            background_color: Background color (BGR)
            
        Returns:
            Rendered image (H, W, 3) in BGR format
        """
        # Initialize output image
        image = np.full((camera.height, camera.width, 3), background_color, dtype=np.uint8)
        
        if len(faces) == 0 or len(vertices) == 0:
            return image
        
        # Default colors if not provided
        if colors is None:
            colors = np.full((len(vertices), 3), 0.8)
        
        # Ensure colors are in [0, 1] range
        if colors.max() > 1.0:
            colors = colors / 255.0
        
        # Transform vertices to camera space for lighting
        vertices_cam = (camera.R @ vertices.T).T + camera.t
        
        # Compute vertex normals in world space, then transform to camera space
        vertex_normals_world = self.compute_vertex_normals(vertices, faces)
        vertex_normals_cam = (camera.R @ vertex_normals_world.T).T
        
        # Project all vertices
        points_2d, depths = self.project_points(vertices, camera)
        
        # Compute face depths for sorting (average of vertex depths)
        face_depths = np.mean(depths[faces], axis=1)
        
        # Compute face centers in camera space for backface culling
        face_centers = np.mean(vertices_cam[faces], axis=1)
        face_normals_cam = (camera.R @ self.compute_face_normals(vertices, faces).T).T
        
        # Backface culling: face normal should point towards camera (negative Z in OpenCV)
        # In camera space, camera is at origin looking along +Z
        # Face is visible if normal points towards camera (has negative Z component or dot with view dir < 0)
        view_dirs = -face_centers / (np.linalg.norm(face_centers, axis=1, keepdims=True) + 1e-8)
        face_visibility = np.sum(face_normals_cam * view_dirs, axis=1) > 0
        
        # Get visible face indices sorted by depth (far to near for painter's algorithm)
        visible_faces = np.where(face_visibility & (face_depths > 0))[0]
        sorted_indices = visible_faces[np.argsort(-face_depths[visible_faces])]
        
        # Render each face
        for face_idx in sorted_indices:
            face = faces[face_idx]
            
            # Get 2D triangle vertices
            pts = points_2d[face].astype(np.int32)
            
            # Check if triangle is within image bounds
            if (pts[:, 0].max() < 0 or pts[:, 0].min() >= camera.width or
                pts[:, 1].max() < 0 or pts[:, 1].min() >= camera.height):
                continue
            
            # Compute lighting for each vertex
            vertex_colors_lit = []
            for v_idx in face:
                normal = vertex_normals_cam[v_idx]
                # Diffuse lighting (light comes from camera direction in this simple model)
                diffuse_intensity = max(0, np.dot(normal, -self.light_dir))
                intensity = self.ambient + self.diffuse * diffuse_intensity
                intensity = min(1.0, intensity)
                
                color = colors[v_idx] * intensity
                vertex_colors_lit.append(color)
            
            # Average color for flat shading (simpler and faster)
            avg_color = np.mean(vertex_colors_lit, axis=0)
            avg_color = np.clip(avg_color * 255, 0, 255).astype(np.uint8)
            
            # Convert RGB to BGR for OpenCV
            bgr_color = (int(avg_color[2]), int(avg_color[1]), int(avg_color[0]))
            
            # Draw filled triangle
            cv2.fillPoly(image, [pts.reshape(-1, 1, 2)], bgr_color)
        
        return image
    
    def render_view(self, vertices: np.ndarray, faces: np.ndarray,
                    colors: Optional[np.ndarray],
                    elevation: float, azimuth: float, roll: float = 0.0,
                    background_color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        """
        Render mesh from a specific viewpoint.
        
        Args:
            vertices: Vertex positions (V, 3)
            faces: Face indices (F, 3)
            colors: Vertex colors (V, 3) in range [0, 1]
            elevation: Elevation angle in degrees
            azimuth: Azimuth angle in degrees
            roll: Roll angle in degrees
            background_color: Background color (BGR)
            
        Returns:
            Rendered image (H, W, 3) in BGR format
        """
        camera = self.create_camera_from_angles(elevation, azimuth, roll)
        return self.render(vertices, faces, colors, camera, background_color)


def normalize_mesh_for_rendering(vertices: np.ndarray) -> Tuple[np.ndarray, dict]:
    """
    Normalize mesh to fit within [-1, 1] cube centered at origin.
    
    Args:
        vertices: Original vertex positions (V, 3)
        
    Returns:
        Tuple of:
            - Normalized vertices (V, 3)
            - Normalization info dict with 'center' and 'scale'
    """
    center = vertices.mean(axis=0)
    centered = vertices - center
    
    max_extent = np.abs(centered).max()
    scale = 1.0 / (max_extent + 1e-8)
    
    normalized = centered * scale
    
    return normalized, {'center': center, 'scale': scale}


def test_opencv_renderer():
    """Test the OpenCV renderer with a simple cube mesh."""
    # Create a simple cube
    vertices = np.array([
        [-0.5, -0.5, -0.5],
        [ 0.5, -0.5, -0.5],
        [ 0.5,  0.5, -0.5],
        [-0.5,  0.5, -0.5],
        [-0.5, -0.5,  0.5],
        [ 0.5, -0.5,  0.5],
        [ 0.5,  0.5,  0.5],
        [-0.5,  0.5,  0.5],
    ], dtype=np.float32)
    
    # Cube faces (two triangles per face)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # Front
        [4, 6, 5], [4, 7, 6],  # Back
        [0, 4, 5], [0, 5, 1],  # Bottom
        [2, 6, 7], [2, 7, 3],  # Top
        [0, 3, 7], [0, 7, 4],  # Left
        [1, 5, 6], [1, 6, 2],  # Right
    ], dtype=np.int32)
    
    # Vertex colors (one color per vertex)
    colors = np.array([
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0],
        [1, 0, 1], [0, 1, 1], [0.5, 0.5, 0.5], [1, 0.5, 0],
    ], dtype=np.float32)
    
    renderer = OpenCVMeshRenderer(image_size=384)
    
    # Render from different angles
    for elev in [0, 30, -30]:
        for azim in [0, 45, 90]:
            image = renderer.render_view(vertices, faces, colors, elev, azim)
            filename = f"/tmp/cube_elev{elev}_azim{azim}.png"
            cv2.imwrite(filename, image)
            print(f"Saved: {filename}")
    
    print("Test complete!")


if __name__ == "__main__":
    test_opencv_renderer()
