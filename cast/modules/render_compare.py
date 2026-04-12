"""cast.modules.render_compare

Render-and-Compare Module for Rotation Estimation.

This module uses OpenCV-based rendering to match MoGe V2's coordinate system.

Coordinate System (MoGe/OpenCV):
    +X: right
    +Y: down  
    +Z: forward (into scene, camera looks along +Z)
"""
import sys
import numpy as np
import cv2
from typing import List, Tuple
from pathlib import Path
import os
import importlib

import torch
from transformers import CLIPProcessor, CLIPModel

# Import our OpenCV-based renderer
from .opencv_renderer import OpenCVMeshRenderer, normalize_mesh_for_rendering

# Blender is optional. Import lazily only if explicitly requested.
bpy = None
BLENDER_AVAILABLE = False


def _try_import_blender() -> bool:
    global bpy, BLENDER_AVAILABLE
    if BLENDER_AVAILABLE and bpy is not None:
        return True
    try:
        bpy = importlib.import_module("bpy")
        BLENDER_AVAILABLE = True
        return True
    except Exception:
        bpy = None
        BLENDER_AVAILABLE = False
        return False

# OpenCV renderer is always available
OPENCV_RENDERER_AVAILABLE = True

# PyTorch3D is now optional (kept for backward compatibility)
try:
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer import (
        FoVPerspectiveCameras,
        MeshRenderer,
        MeshRasterizer,
        PointLights,
        RasterizationSettings,
        SoftPhongShader,
        Materials,
        TexturesVertex,
        BlendParams,
        look_at_view_transform,
    )
    PYTORCH3D_AVAILABLE = True
except ImportError as e:
    PYTORCH3D_AVAILABLE = False
    Meshes = FoVPerspectiveCameras = MeshRenderer = MeshRasterizer = PointLights = None
    RasterizationSettings = SoftPhongShader = Materials = TexturesVertex = BlendParams = None
    look_at_view_transform = None
    print(f"Note: PyTorch3D renderer unavailable (using OpenCV renderer): {e}")

# Try to import Orient-Anything (v1)
try:
    orient_anything_path = Path(__file__).parent.parent.parent / "thirdparty" / "Orient-Anything"
    if orient_anything_path.exists() and str(orient_anything_path) not in sys.path:
        sys.path.insert(0, str(orient_anything_path))
    from orient_anything_wrapper import OrientAnythingPredictor, ORIENT_ANYTHING_AVAILABLE
except ImportError as e:
    ORIENT_ANYTHING_AVAILABLE = False
    OrientAnythingPredictor = None
    print(f"Warning: Orient-Anything not available: {e}")

# Try to import Orient-Anything V2 (uses subprocess, no import conflicts)
try:
    orient_anything_v2_path = Path(__file__).parent.parent.parent / "thirdparty" / "Orient_Anything_v2"
    if orient_anything_v2_path.exists():
        if str(orient_anything_v2_path) not in sys.path:
            sys.path.insert(0, str(orient_anything_v2_path))
        from orient_anything_v2_wrapper import OrientAnythingV2Predictor, ORIENT_ANYTHING_V2_AVAILABLE
    else:
        ORIENT_ANYTHING_V2_AVAILABLE = False
        OrientAnythingV2Predictor = None
        print(f"Warning: Orient-Anything V2 path not found: {orient_anything_v2_path}")
except Exception as e:
    ORIENT_ANYTHING_V2_AVAILABLE = False
    OrientAnythingV2Predictor = None
    print(f"Warning: Orient-Anything V2 not available: {e}")

from ..core.common import Mesh3D, DetectedObject
from ..utils.api_clients import QwenVLClient
from ..utils.image_utils import load_image

NUM_DEBUG = None

class RenderCompareModule:
    """Module for rotation estimation using render-and-compare approach"""
    
    def __init__(self, backend: str = "qwen"):
        """
        Initialize the render-and-compare module
        
        Args:
            backend: Backend to use for orientation matching ("qwen", "clip", "orient_anything", or "orient_anything_v2")
        """
        self.backend = backend.lower()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize backend-specific models
        self.qwen_client = None
        self.clip_model = None
        self.clip_processor = None
        self.orient_anything_model = None
        self.orient_anything_v2_model = None
        
        if self.backend == "qwen":
            self.qwen_client = QwenVLClient()
        elif self.backend == "clip":
            self._initialize_clip()
        elif self.backend == "orient_anything":
            self._initialize_orient_anything()
        elif self.backend == "orient_anything_v2":
            self._initialize_orient_anything_v2()
        else:
            raise ValueError(f"Unknown backend: {backend}. Choose 'qwen', 'clip', 'orient_anything', or 'orient_anything_v2'")
        
        # Rendering parameters
        self.image_size = 384    # Size of each rendered image
        
        # Elevation angles (in degrees)
        self.elevations = [ -60., -30., 0., 30., 60.]  # Low, medium, high viewpoints
        
        # Azimuth angles (in degrees) - evenly distributed around object
        self.azimuths   = [i * 45 for i in range(8)]  # 0, 45, 90, 135, 180, 225, 270, 315
        
        # Roll angles (in degrees) - camera rotation around viewing axis
        self.rolls      = [0., 90., 180., 270.]  # 4 roll angles

        if NUM_DEBUG is not None:
            self.elevations = self.elevations[:NUM_DEBUG]
            self.azimuths   = self.azimuths[:NUM_DEBUG]
            self.rolls      = self.rolls[:NUM_DEBUG]
        
        # Calculated counts
        self.num_elevations = len(self.elevations)
        self.num_azimuths = len(self.azimuths)
        self.num_rolls = len(self.rolls)
        self.total_views = self.num_elevations * self.num_azimuths * self.num_rolls

        # ------------------------------------------------------------------
        # Coordinate system conventions (UNIFIED with MoGe V2)
        # ------------------------------------------------------------------
        # We now use MoGe/OpenCV coordinate convention:
        #   +X: right, +Y: down, +Z: forward (camera looks along +Z)
        #
        # This matches the point cloud coordinate system from depth estimation,
        # eliminating the need for coordinate conversions between rendering
        # and depth data.
        #
        # The rotation returned by this module is the object-to-camera rotation
        # in the MoGe/OpenCV camera frame.
        # ------------------------------------------------------------------

        # Initialize OpenCV renderer (always available)
        self._opencv_renderer = OpenCVMeshRenderer(image_size=self.image_size)
        self._renderer_available = True  # OpenCV renderer is always available
        
        # Keep PyTorch3D initialization for backward compatibility (optional)
        self._pytorch3d_available = PYTORCH3D_AVAILABLE
        if self._pytorch3d_available:
            self._initialize_pytorch3d_renderer()
        
        print(f"RenderCompareModule initialized with backend: {self.backend}")
        print(f"Renderer: OpenCV (MoGe-compatible coordinates)")
        print(f"Total views: {self.total_views} ({self.num_elevations} elevations × {self.num_azimuths} azimuths × {self.num_rolls} rolls)")
    
    def _view_indices_from_linear(self, index: int) -> Tuple[int, int, int]:
        """Convert linear index into (elevation, azimuth, roll) indices."""
        views_per_elevation = self.num_azimuths * self.num_rolls
        elev_idx = index // views_per_elevation
        remainder = index % views_per_elevation
        azim_idx = remainder // self.num_rolls
        roll_idx = remainder % self.num_rolls
        return elev_idx, azim_idx, roll_idx

    def _view_angles_from_index(self, index: int) -> Tuple[float, float, float]:
        """Return (elevation, azimuth, roll) angles for a given view index."""
        elev_idx, azim_idx, roll_idx = self._view_indices_from_linear(index)
        elevation = self.elevations[elev_idx]
        azimuth = self.azimuths[azim_idx]
        roll = self.rolls[roll_idx]
        return elevation, azimuth, roll

    def verify_coordinate_conversion(self) -> None:
        """
        Debug utility: Print transformed axes for a known view to verify
        coordinate system conversion is correct.
        
        For elev=0, azim=0, roll=0:
        - In OpenGL camera frame, the camera looks down -Z
        - Object's +X should appear to the right in the image
        - Object's +Y should appear up in the image
        - Object's -Z should be into the screen (towards camera)
        """
        if not self._renderer_available:
            print("Cannot verify: PyTorch3D not available")
            return
        
        print("\n" + "="*60)
        print("COORDINATE CONVERSION VERIFICATION")
        print("="*60)
        
        # Test with canonical view (elev=0, azim=0, roll=0)
        R_p3d, T_p3d = look_at_view_transform(
            dist=self.camera_distance,
            elev=0.0,
            azim=0.0,
            degrees=True,
            device=self.device,
        )
        
        R_gl = (self._C_P3D_TO_GL @ R_p3d[0]).cpu().numpy()
        T_gl = (self._C_P3D_TO_GL @ T_p3d[0]).cpu().numpy()
        
        # Unit axes in object frame
        X_obj = np.array([1, 0, 0])
        Y_obj = np.array([0, 1, 0])
        Z_obj = np.array([0, 0, 1])
        
        # Transform to camera frame (OpenGL)
        X_cam = R_gl @ X_obj
        Y_cam = R_gl @ Y_obj
        Z_cam = R_gl @ Z_obj
        
        print(f"PyTorch3D camera frame: +X left, +Y up, +Z forward")
        print(f"OpenGL camera frame: +X right, +Y up, -Z forward")
        print(f"Conversion matrix C = diag([-1, 1, -1])")
        print()
        print(f"For view elev=0, azim=0, roll=0:")
        print(f"  R_p3d:\n{R_p3d[0].cpu().numpy()}")
        print(f"  T_p3d: {T_p3d[0].cpu().numpy()}")
        print(f"  R_gl:\n{R_gl}")
        print(f"  T_gl: {T_gl}")
        print()
        print(f"Object axes in camera (OpenGL) frame:")
        print(f"  Object +X -> Camera: {X_cam} (expect ~[1,0,0] = right)")
        print(f"  Object +Y -> Camera: {Y_cam} (expect ~[0,1,0] = up)")
        print(f"  Object +Z -> Camera: {Z_cam} (expect ~[0,0,-1] = into screen)")
        print()
        
        # Sanity check
        if np.allclose(X_cam, [1, 0, 0], atol=0.1):
            print("✓ X-axis transformation looks correct")
        else:
            print("✗ WARNING: X-axis transformation may be incorrect!")
        
        print("="*60 + "\n")

    def _initialize_pytorch3d_renderer(self) -> None:
        """Configure PyTorch3D renderer components"""
        self.raster_settings = RasterizationSettings(
            image_size=self.image_size,
            blur_radius=0.0,
            faces_per_pixel=1,
            cull_backfaces=True,
            bin_size=0,
            max_faces_per_bin=200000,
        )
        # Simple white background with soft specular lighting
        self.blend_params = BlendParams(background_color=(1.0, 1.0, 1.0))
        self.lights = PointLights(device=self.device, location=[[2.0, 2.0, 2.0]])
        self.materials = Materials(
            device=self.device,
            specular_color=[[0.3, 0.3, 0.3]],
            shininess=32.0,
        )
        self.camera_distance = 2.4

    def _initialize_clip(self):
        """Initialize CLIP model and processor"""
        print("Loading CLIP model...")
        model_name = "openai/clip-vit-large-patch14-336"
        self.clip_model = CLIPModel.from_pretrained(model_name)
        self.clip_processor = CLIPProcessor.from_pretrained(model_name)
        
        # Move to GPU if available
        self.clip_model = self.clip_model.to(self.device)
        self.clip_model.eval()
        
        print(f"CLIP model loaded on device: {self.device}")
    
    def _initialize_orient_anything(self):
        """Initialize Orient-Anything model"""
        if not ORIENT_ANYTHING_AVAILABLE:
            raise RuntimeError("Orient-Anything is not available. Please install the required dependencies.")
        
        print("Loading Orient-Anything model...")
        cache_dir = str(Path(__file__).parent.parent.parent / "thirdparty" / "Orient-Anything")
        self.orient_anything_model = OrientAnythingPredictor(cache_dir=cache_dir)
        print("Orient-Anything model loaded successfully")
    
    def _initialize_orient_anything_v2(self):
        """Initialize Orient-Anything V2 model (VGGT-based)"""
        if not ORIENT_ANYTHING_V2_AVAILABLE:
            raise RuntimeError("Orient-Anything V2 is not available. Please install the required dependencies.")
        
        print("Loading Orient-Anything V2 model...")
        cache_dir = str(Path(__file__).parent.parent.parent / "thirdparty" / "Orient_Anything_v2")
        # Note: remove_background=False to match app.py test setting
        self.orient_anything_v2_model = OrientAnythingV2Predictor(cache_dir=cache_dir, remove_background=False)
        print("Orient-Anything V2 model loaded successfully")
    
    def _mesh3d_to_pytorch3d(self, mesh: Mesh3D) -> object:
        """Convert Mesh3D dataclass to PyTorch3D Meshes structure"""
        if not self._renderer_available:
            raise RuntimeError("PyTorch3D renderer is unavailable")
        verts = torch.from_numpy(mesh.vertices.astype(np.float32)).unsqueeze(0).to(self.device)
        faces = torch.from_numpy(mesh.faces.astype(np.int64)).unsqueeze(0).to(self.device)
        if mesh.textures is not None and mesh.textures.shape[0] == mesh.vertices.shape[0]:
            colors = mesh.textures.astype(np.float32)
        else:
            colors = np.full_like(mesh.vertices, 0.8, dtype=np.float32)

        colors = colors.reshape(mesh.vertices.shape[0], -1)
        if colors.shape[1] < 3:
            pad = np.repeat(colors[:, -1:], 3 - colors.shape[1], axis=1)
            colors = np.concatenate([colors, pad], axis=1)
        elif colors.shape[1] > 3:
            colors = colors[:, :3]

        verts_features = torch.from_numpy(colors).unsqueeze(0).to(self.device)
        textures = TexturesVertex(verts_features=verts_features)
        return Meshes(verts=verts, faces=faces, textures=textures).to(self.device)

    def _build_renderer(self, cameras: object) -> object:
        rasterizer = MeshRasterizer(cameras=cameras, raster_settings=self.raster_settings)
        shader = SoftPhongShader(
            device=self.device,
            cameras=cameras,
            lights=self.lights,
            materials=self.materials,
            blend_params=self.blend_params,
        )
        return MeshRenderer(rasterizer=rasterizer, shader=shader)

    def _create_camera(self, elevation: float, azimuth: float, roll: float) -> object:
        R, T = look_at_view_transform(
            dist=self.camera_distance,
            elev=elevation,
            azim=azimuth,
            degrees=True,
            device=self.device,
        )
        if abs(roll) > 1e-3:
            roll_rad = np.deg2rad(roll)
            cos_phi = np.cos(roll_rad)
            sin_phi = np.sin(roll_rad)
            roll_matrix = torch.tensor(
                [[[cos_phi, -sin_phi, 0.0],
                  [sin_phi,  cos_phi, 0.0],
                  [0.0,      0.0,     1.0]]],
                dtype=torch.float32,
                device=self.device,
            )
            R = torch.bmm(roll_matrix, R)
        return FoVPerspectiveCameras(device=self.device, R=R, T=T)

    def _render_single_view(self, mesh: object, elevation: float, azimuth: float, roll: float,
                             output_path: str) -> bool:
        try:
            cameras = self._create_camera(elevation, azimuth, roll)
            renderer = self._build_renderer(cameras)
            images = renderer(mesh)
            # Convert RGBA to uint8 BGR for OpenCV
            image_rgb = images[0, ..., :3].clamp(0.0, 1.0).cpu().numpy()
            image_bgr = cv2.cvtColor((image_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, image_bgr)
            return True
        except Exception as e:
            print(f"Error rendering view (elev={elevation}, azim={azimuth}, roll={roll}): {e}")
            return False

    def _render_all_views_opencv(self, mesh: Mesh3D, output_dir: Path) -> List[str]:
        """
        Render all viewpoints of the mesh using OpenCV renderer.
        
        This renderer uses MoGe/OpenCV coordinate convention:
            +X: right, +Y: down, +Z: forward
        
        Args:
            mesh: 3D mesh to render
            output_dir: Directory to save rendered images
            
        Returns:
            List of rendered image paths
        """
        # Normalize mesh for rendering
        vertices_norm, norm_info = normalize_mesh_for_rendering(mesh.vertices)
        
        # Get vertex colors
        if mesh.textures is not None and mesh.textures.shape[0] == mesh.vertices.shape[0]:
            colors = mesh.textures.astype(np.float32)
            if colors.max() > 1.0:
                colors = colors / 255.0
        else:
            colors = np.full((len(mesh.vertices), 3), 0.8, dtype=np.float32)
        
        # Ensure colors have 3 channels
        colors = colors.reshape(mesh.vertices.shape[0], -1)
        if colors.shape[1] < 3:
            colors = np.repeat(colors[:, :1], 3, axis=1)
        elif colors.shape[1] > 3:
            colors = colors[:, :3]
        
        rendered_paths: List[str] = []
        
        print(f"Rendering {self.total_views} views using OpenCV renderer (MoGe coordinates)...")
        print(f"  ({self.num_elevations} elevations × {self.num_azimuths} azimuths × {self.num_rolls} rolls)")
        
        view_count = 0
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        for elevation in self.elevations:
            for azimuth in self.azimuths:
                for roll in self.rolls:
                    filename = f"render_elev_{elevation}_azim_{azimuth}_roll_{roll}.png"
                    output_path = output_dir / filename
                    
                    try:
                        # Render view using OpenCV renderer
                        image = self._opencv_renderer.render_view(
                            vertices_norm, mesh.faces, colors,
                            elevation, azimuth, roll
                        )
                        cv2.imwrite(str(output_path), image)
                        rendered_paths.append(str(output_path))
                        view_count += 1
                        print(f"  Rendered view {view_count}/{self.total_views}", end='\r')
                    except Exception as e:
                        print(f"\n  Failed to render view elev={elevation}, azim={azimuth}, roll={roll}: {e}")
        
        print()  # New line after progress
        print(f"Rendered {len(rendered_paths)} views successfully")
        return rendered_paths
        
    def _render_all_views_pytorch3d(self, mesh: Mesh3D, output_dir: Path) -> List[str]:
        """
        Render all viewpoints of the mesh using PyTorch3D (legacy, for backward compatibility).
        
        Args:
            mesh: 3D mesh to render
            output_dir: Directory to save rendered images
            
        Returns:
            List of rendered image paths
        """
        if not self._pytorch3d_available:
            print("PyTorch3D renderer not available; falling back to OpenCV renderer")
            return self._render_all_views_opencv(mesh, output_dir)

        try:
            mesh_p3d = self._mesh3d_to_pytorch3d(mesh)
        except Exception as exc:
            print(f"Failed to convert mesh for PyTorch3D rendering: {exc}")
            return []

        rendered_paths: List[str] = []
        
        print(f"Rendering {self.total_views} views ({self.num_elevations} elevations × {self.num_azimuths} azimuths × {self.num_rolls} rolls)...")
        
        view_count = 0
        output_dir = Path(output_dir)
        for elevation in self.elevations:
            for azimuth in self.azimuths:
                for roll in self.rolls:
                    # Keep naming/layout stable for downstream matching.
                    filename = f"render_elev_{elevation}_azim_{azimuth}_roll_{roll}.png"
                    output_path = output_dir / filename
                    
                    # Render view
                    success = self._render_single_view(mesh_p3d, elevation, azimuth, roll, str(output_path))
                    
                    if success:
                        rendered_paths.append(str(output_path))
                        view_count += 1
                        print(f"  Rendered view {view_count}/{self.total_views}", end='\r')
                    else:
                        print(f"  Failed to render view elev={elevation}, azim={azimuth}, roll={roll}")
        
        print()  # New line after progress
        return rendered_paths

    def _render_all_views_blender(self, mesh: Mesh3D, output_dir: Path) -> List[str]:
        # Blender backend is intentionally not supported on this server environment.
        if not _try_import_blender():
            raise RuntimeError(
                "Blender renderer requested but Blender (bpy) is unavailable. "
                "Use renderer='opencv' instead."
            )
        raise RuntimeError(
            "Blender renderer backend is deprecated/unsupported in this pipeline. "
            "Use renderer='opencv'."
        )

    def render_all_views(self, mesh: Mesh3D, output_dir: Path, renderer: str = "opencv") -> List[str]:
        """Render all viewpoints of the mesh.

        Args:
            mesh: 3D mesh to render
            output_dir: Directory to save rendered images
            renderer: 'opencv' (default, MoGe-compatible), 'pytorch3d' (legacy), or 'blender' (deprecated)
        """
        renderer = (renderer or "opencv").lower()
        if renderer == "opencv":
            return self._render_all_views_opencv(mesh, output_dir)
        if renderer == "pytorch3d":
            return self._render_all_views_pytorch3d(mesh, output_dir)
        if renderer == "blender":
            return self._render_all_views_blender(mesh, output_dir)
        raise ValueError(f"Unknown renderer: {renderer}. Choose 'opencv', 'pytorch3d', or 'blender'.")
    
    def create_comparison_grid(self, rendered_paths: List[str], 
                              output_path: str) -> np.ndarray:
        """
        Create a grid image with numbered annotations
        Grid layout: columns=azimuths, rows=elevations*rolls
        
        Args:
            rendered_paths: List of rendered image paths
            output_path: Path to save the grid image
            
        Returns:
            Grid image as numpy array
        """
        expected_count = self.total_views
        if len(rendered_paths) != expected_count:
            print(f"Warning: Expected {expected_count} rendered images, got {len(rendered_paths)}")
        
        # Load images
        images = []
        for path in rendered_paths:
            if os.path.exists(path):
                img = cv2.imread(path)
                if img is not None:
                    img = cv2.resize(img, (self.image_size, self.image_size))
                    images.append(img)
                else:
                    # Create placeholder if image failed to load
                    placeholder = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
                    images.append(placeholder)
            else:
                # Create placeholder if file doesn't exist
                placeholder = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
                images.append(placeholder)
        
        # Pad with placeholders if needed
        while len(images) < expected_count:
            placeholder = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            images.append(placeholder)
        
        # Create grid: rows = elevations * rolls, columns = azimuths
        num_rows = self.num_elevations * self.num_rolls
        num_cols = self.num_azimuths
        grid_height = num_rows * self.image_size
        grid_width = num_cols * self.image_size
        grid_image = np.zeros((grid_height, grid_width, 3), dtype=np.uint8)
        
        # Place images in grid with annotations
        for idx in range(len(images)):
            # Calculate grid position from linear index
            elev_idx, azim_idx, roll_idx = self._view_indices_from_linear(idx)

            row = elev_idx * self.num_rolls + roll_idx   # rows = elevations * rolls
            col = azim_idx                               # cols = azimuths
            
            if row < num_rows and col < num_cols:
                y_start = row * self.image_size
                y_end = (row + 1) * self.image_size
                x_start = col * self.image_size
                x_end = (col + 1) * self.image_size
                
                # Place image
                grid_image[y_start:y_end, x_start:x_end] = images[idx]
                
                # Add number annotation
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.0
                thickness = 2
                
                # Position number in top-left corner
                text = str(idx)
                text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
                
                # White background for number
                cv2.rectangle(grid_image, 
                            (x_start + 5, y_start + 5),
                            (x_start + text_size[0] + 15, y_start + text_size[1] + 15),
                            (255, 255, 255), -1)
                
                # Black text
                cv2.putText(grid_image, text, 
                          (x_start + 10, y_start + text_size[1] + 10),
                          font, font_scale, (0, 0, 0), thickness)
        
        # Save grid image
        cv2.imwrite(output_path, grid_image)
        print(f"Created comparison grid: {output_path} ({num_rows} rows × {num_cols} cols)")
        
        return grid_image
    
    def _extract_clip_features(self, image_rgb: np.ndarray) -> torch.Tensor:
        """
        Extract CLIP features from an image
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            
        Returns:
            CLIP image features as tensor
        """        
        # Process image with CLIP processor
        from PIL import Image
        pil_image = Image.fromarray(image_rgb.astype(np.uint8))
        
        inputs = self.clip_processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Extract features
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs)
            # Normalize features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features
    
    def query_best_orientation_clip(self, rendered_paths: List[str], 
                                    cropped_object: np.ndarray) -> int:
        """
        Use CLIP to find the best matching orientation
        
        Args:
            rendered_paths: List of paths to rendered views
            cropped_object: Cropped image of the object from original scene
            
        Returns:
            Index of best matching view (0-23)
        """
        print("Computing CLIP features for cropped object...")
        # Extract features from cropped object, it's already in RGB
        object_features = self._extract_clip_features(cropped_object)
        
        print(f"Computing CLIP features for {len(rendered_paths)} rendered views...")
        # Extract features from all rendered views
        rendered_features = []
        for i, path in enumerate(rendered_paths):
            if os.path.exists(path):
                rendered_img = load_image(path)
                if rendered_img is not None:
                    features = self._extract_clip_features(rendered_img)
                    rendered_features.append(features)
                else:
                    # Create zero features for failed loads
                    rendered_features.append(torch.zeros_like(object_features))
            else:
                # Create zero features for missing files
                rendered_features.append(torch.zeros_like(object_features))
            
            if (i + 1) % 8 == 0:
                print(f"  Processed {i + 1}/{len(rendered_paths)} views", end='\r')
        
        print(f"  Processed {len(rendered_paths)}/{len(rendered_paths)} views")
        
        # Stack all features
        rendered_features = torch.cat(rendered_features, dim=0)  # (N, feature_dim)
        
        # Compute cosine similarities
        similarities = torch.matmul(rendered_features, object_features.T).squeeze()
        
        # Find best match
        best_idx = torch.argmax(similarities).item()
        best_similarity = similarities[best_idx].item()
        
        print(f"Best match: view {best_idx} with similarity {best_similarity:.4f}")
        
        return best_idx
    
    def _compute_angle_difference(self, angle1: float, angle2: float, period: float = 360.0) -> float:
        """
        Compute the minimum angular difference between two angles
        
        Args:
            angle1: First angle in degrees
            angle2: Second angle in degrees
            period: Period of the angle (360 for azimuth, 180 for elevation, etc.)
            
        Returns:
            Minimum angular difference in degrees (0 to period/2)
        """
        # Normalize angles to [0, period)
        angle1 = angle1 % period
        angle2 = angle2 % period
        
        # Compute difference
        diff = abs(angle1 - angle2)
        
        # Take the shorter path around the circle
        if diff > period / 2:
            diff = period - diff
        
        return diff
    
    def _compute_angle_similarity(self, diff: float, max_diff: float) -> float:
        """
        Convert angle difference to similarity score (0-1)
        
        Args:
            diff: Angle difference in degrees
            max_diff: Maximum possible difference (for normalization)
            
        Returns:
            Similarity score (1.0 for identical, 0.0 for maximum difference)
        """
        # Use cosine-based similarity: 1 when diff=0, 0 when diff=max_diff
        return np.cos(np.pi * diff / (2 * max_diff))
    
    def predict_orientation_orient_anything(self, cropped_object: np.ndarray) -> Tuple[float, float, float, float]:
        """
        Use Orient-Anything to directly predict orientation angles.
        
        Args:
            cropped_object: Cropped image of the object from original scene (RGB)
            
        Returns:
            Tuple of (elevation, azimuth, roll, confidence) - all angles in degrees
        """
        if self.orient_anything_model is None:
            raise RuntimeError("Orient-Anything model not initialized")
        
        print("Predicting orientation using Orient-Anything (direct mode)...")
        
        # Convert numpy array to PIL Image
        from PIL import Image
        pil_image = Image.fromarray(cropped_object.astype(np.uint8))
        
        # Predict orientation from cropped object
        pred_angles = self.orient_anything_model.predict_orientation(pil_image)
        
        pred_azimuth = pred_angles['azimuth']  # 0-360
        pred_elevation = pred_angles['elevation']  # -90 to 90
        pred_roll = pred_angles['roll']  # -180 to 180
        confidence = pred_angles['confidence']
        
        print(f"Orient-Anything prediction: azimuth={pred_azimuth:.1f}°, elevation={pred_elevation:.1f}°, roll={pred_roll:.1f}° (confidence={confidence:.3f})")
        
        return pred_elevation, pred_azimuth, pred_roll, confidence

    def predict_orientation_orient_anything_v2(self, cropped_object: np.ndarray) -> Tuple[float, float, float, float]:
        """
        Use Orient-Anything V2 (VGGT-based) to directly predict orientation angles.
        
        Args:
            cropped_object: Cropped image of the object from original scene (RGB)
            
        Returns:
            Tuple of (elevation, azimuth, roll, confidence) - all angles in degrees
        """
        if self.orient_anything_v2_model is None:
            raise RuntimeError("Orient-Anything V2 model not initialized")
        
        print("Predicting orientation using Orient-Anything V2 (direct mode)...")
        
        # Convert numpy array to PIL Image
        from PIL import Image
        pil_image = Image.fromarray(cropped_object.astype(np.uint8))
        
        # Predict orientation from cropped object
        pred_angles = self.orient_anything_v2_model.predict_orientation(pil_image)
        
        pred_azimuth = pred_angles['azimuth']  # 0-360
        pred_elevation = pred_angles['elevation']  # -90 to 90
        pred_roll = pred_angles['roll']  # -180 to 180
        confidence = pred_angles['confidence']  # alpha: 0, 1, 2, or 4
        
        print(f"Orient-Anything V2 prediction: azimuth={pred_azimuth:.1f}°, elevation={pred_elevation:.1f}°, roll={pred_roll:.1f}° (alpha={confidence})")
        
        return pred_elevation, pred_azimuth, pred_roll, confidence

    def get_rotation_from_angles_oa2(self, azimuth: float, elevation: float, roll: float) -> np.ndarray:
        """
        Get rotation matrix from Orient-Anything V2 angles.
        
        Uses the SAME formula as OA2's angles_to_matrix:
            R = Rz(roll) @ Rx(elevation - π/2) @ Rz(-azimuth)
        
        This is based on:
        https://github.com/xingyizhou/StarMap/blob/26223a6c766eab3c22cddae87c375150f84f804d/tools/EvalCls.py#L20
        
        Args:
            azimuth: Azimuth angle in degrees (0-360)
            elevation: Elevation/polar angle in degrees (-90 to 90)
            roll: Roll/in-plane rotation angle in degrees (-180 to 180)
            
        Returns:
            3x3 rotation matrix
        """
        # Convert to radians
        azi = np.deg2rad(azimuth)
        ele = np.deg2rad(elevation)
        rol = np.deg2rad(roll)
        
        # OA2's angles_to_matrix formula: R = Rz(rol) @ Rx(ele - π/2) @ Rz(-azi)
        # Expanded form (same as utils/utils.py):
        cos_azi, sin_azi = np.cos(azi), np.sin(azi)
        cos_ele, sin_ele = np.cos(ele), np.sin(ele)
        cos_rol, sin_rol = np.cos(rol), np.sin(rol)
        
        element1 = cos_rol * cos_azi - sin_rol * cos_ele * sin_azi
        element2 = sin_rol * cos_azi + cos_rol * cos_ele * sin_azi
        element3 = sin_ele * sin_azi
        element4 = -cos_rol * sin_azi - sin_rol * cos_ele * cos_azi
        element5 = -sin_rol * sin_azi + cos_rol * cos_ele * cos_azi
        element6 = sin_ele * cos_azi
        element7 = sin_rol * sin_ele
        element8 = -cos_rol * sin_ele
        element9 = cos_ele
        
        # Build rotation matrix - OA2 uses row-major order
        # torch.cat((element1, element2, element3, element4, element5, element6, element7, element8, element9), dim=1)
        # reshaped to 3x3 row-major: [[e1,e2,e3], [e4,e5,e6], [e7,e8,e9]]
        R = np.array([
            [element1, element2, element3],
            [element4, element5, element6],
            [element7, element8, element9]
        ], dtype=np.float32)
        
        return R

    def query_best_orientation_orient_anything(self, rendered_paths: List[str],
                                               cropped_object: np.ndarray) -> int:
        """
        Use Orient-Anything to find the best matching orientation (legacy grid-matching mode)
        
        NOTE: This method is kept for backward compatibility. For better accuracy,
        use predict_orientation_orient_anything() + get_rotation_from_angles() instead.
        
        Args:
            rendered_paths: List of paths to rendered views
            cropped_object: Cropped image of the object from original scene (RGB)
            
        Returns:
            Index of best matching view
        """
        pred_elevation, pred_azimuth, pred_roll, confidence = self.predict_orientation_orient_anything(cropped_object)
        
        # Normalize predicted roll to 0-360 range to match our rendering convention
        pred_roll_normalized = (pred_roll + 360) % 360
        
        print("Comparing predicted orientation against rendered view grid...")
        similarities = np.zeros(self.total_views)

        for idx in range(self.total_views):
            elevation, azimuth, roll = self._view_angles_from_index(idx)
            rendered_roll = (roll + 360) % 360

            azim_diff = self._compute_angle_difference(pred_azimuth, azimuth, period=360.0)
            elev_diff = self._compute_angle_difference(pred_elevation, elevation, period=180.0)
            roll_diff = self._compute_angle_difference(pred_roll_normalized, rendered_roll, period=360.0)

            azim_sim = self._compute_angle_similarity(azim_diff, max_diff=180.0)
            elev_sim = self._compute_angle_similarity(elev_diff, max_diff=90.0)
            roll_sim = self._compute_angle_similarity(roll_diff, max_diff=180.0)

            similarities[idx] = azim_sim * elev_sim * roll_sim

        best_idx = int(np.argmax(similarities))
        best_similarity = similarities[best_idx]
        elevation, azimuth, roll = self._view_angles_from_index(best_idx)

        print(f"Best match: view {best_idx} with similarity {best_similarity:.4f}")
        print(f"  View angles: azimuth={azimuth:.1f}°, elevation={elevation:.1f}°, roll={roll:.1f}°")

        return best_idx
    
    def query_best_orientation(self, grid_image: np.ndarray, 
                              cropped_object: np.ndarray) -> int:
        """
        Use Qwen-VL to find the best matching orientation
        
        Args:
            grid_image: Grid of rendered views
            cropped_object: Cropped image of the object from original scene
            
        Returns:
            Index of best matching view (0 to total_views-1)
        """
        num_rows = self.num_elevations * self.num_rolls
        num_cols = self.num_azimuths
        max_index = self.total_views - 1
        
        system_prompt = f"""
You are an expert in 3D object analysis and orientation matching.
You will be shown two images:
1. A grid of {self.total_views} rendered views of a 3D object ({num_rows} rows x {num_cols} columns, numbered 0-{max_index})
2. A cropped image of the same object from a real scene

Your task is to identify which numbered view in the grid has the most similar orientation/pose to the object in the cropped image.

Consider:
- Object orientation and viewing angle
- Visible surfaces and features
- Lighting and shadows (but focus more on geometry)
- Overall pose similarity

Respond with ONLY the number (0-{max_index}) of the best matching view.
"""
        
        user_prompt = f"""
Please analyze the grid of rendered views and the cropped object image.
Identify which numbered view (0-{max_index}) in the grid has the most similar orientation to the object in the cropped image.

Return only the number of the best matching view.
"""
        
        try:
            # Create a combined image for analysis
            # Resize cropped object to match grid cell size
            cropped_resized = cv2.resize(cropped_object, (self.image_size, self.image_size))
            
            # Create combined image: grid on top, cropped object on bottom
            combined_height = grid_image.shape[0] + self.image_size + 20  # 20px spacing
            combined_width = max(grid_image.shape[1], self.image_size)
            combined_image = np.ones((combined_height, combined_width, 3), dtype=np.uint8) * 255
            
            # Place grid image
            combined_image[:grid_image.shape[0], :grid_image.shape[1]] = grid_image
            
            # Add label for reference image
            cv2.putText(combined_image, "Reference Object:", 
                       (10, grid_image.shape[0] + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            
            # Place cropped object
            y_start = grid_image.shape[0] + 20
            combined_image[y_start:y_start + self.image_size, :self.image_size] = cropped_resized
            import datetime 
            from imageio.v2 import imsave
            imsave(f"combined_image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", combined_image)
            
            # Query Qwen-VL
            response = self.qwen_client.analyze_image(
                combined_image, system_prompt, user_prompt
            )
            
            # Parse response to get the index
            try:
                # Extract number from response
                import re
                numbers = re.findall(r'\b(\d+)\b', response)
                if numbers:
                    best_idx = int(numbers[0])
                    if 0 <= best_idx < self.total_views:
                        return best_idx
                    else:
                        print(f"Warning: Invalid index {best_idx} from Qwen-VL (expected 0-{max_index}), using 0")
                        return 0
                else:
                    print(f"Warning: No valid index found in response: {response}")
                    return 0
                    
            except Exception as e:
                print(f"Error parsing Qwen-VL response: {e}")
                print(f"Raw response: {response}")
                return 0
                
        except Exception as e:
            print(f"Error querying Qwen-VL for orientation: {e}")
            return 0
    
    def get_rotation_from_angles(self, elevation: float, azimuth: float, roll: float) -> np.ndarray:
        """
        Get rotation matrix from continuous angles.

        Returns the object-to-camera rotation matrix in MoGe/OpenCV coordinate system:
            +X: right, +Y: down, +Z: forward (camera looks along +Z)

        The rotation R transforms object coordinates to camera coordinates:
            X_camera = R @ X_object

        This method uses the SAME logic as OpenCVMeshRenderer.create_camera_from_angles()
        to ensure consistency between rendering and pose estimation.

        Args:
            elevation: Elevation angle in degrees
            azimuth: Azimuth angle in degrees
            roll: Roll angle in degrees

        Returns:
            3x3 rotation matrix in MoGe/OpenCV coordinate system
        """
        from scipy.spatial.transform import Rotation

        camera_distance = 2.4  # Same as OpenCVMeshRenderer
        
        # Convert to radians
        elev_rad = np.deg2rad(elevation)
        azim_rad = np.deg2rad(azimuth)
        roll_rad = np.deg2rad(roll)
        
        # Camera position on a sphere around the origin
        # In OpenCV coords: +Y is down, so we negate elevation effect on Y
        x = camera_distance * np.cos(elev_rad) * np.sin(azim_rad)
        y = -camera_distance * np.sin(elev_rad)  # Negative because +Y is down
        z = -camera_distance * np.cos(elev_rad) * np.cos(azim_rad)  # Negative to be behind origin
        
        camera_pos = np.array([x, y, z])
        target = np.array([0.0, 0.0, 0.0])
        
        # Forward direction (camera looks along +Z in camera space)
        forward = target - camera_pos
        forward = forward / (np.linalg.norm(forward) + 1e-8)
        
        # Up direction (in world space, -Y as up since +Y is down in OpenCV)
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
        
        return R_world_to_cam.astype(np.float32)

    def get_rotation_from_index(self, index: int) -> np.ndarray:
        """
        Get rotation matrix from view index.

        Returns the object-to-camera rotation matrix in MoGe/OpenCV coordinate system:
            +X: right, +Y: down, +Z: forward (camera looks along +Z)

        Args:
            index: Linear view index

        Returns:
            3x3 rotation matrix in MoGe/OpenCV coordinate system
        """
        if not (0 <= index < self.total_views):
            print(f"Warning: Invalid index {index}, using 0")
            index = 0

        views_per_elevation = self.num_azimuths * self.num_rolls
        elev_idx = index // views_per_elevation
        remainder = index % views_per_elevation
        azim_idx = remainder // self.num_rolls
        roll_idx = remainder % self.num_rolls

        elevation = float(self.elevations[elev_idx])
        azimuth   = float(self.azimuths[azim_idx])
        roll      = float(self.rolls[roll_idx])

        print(f"Selected view {index}: elevation={elevation}°, azimuth={azimuth}°, roll={roll}°")

        return self.get_rotation_from_angles(elevation, azimuth, roll)


    def _create_matted_image(self, cropped_image: np.ndarray, cropped_mask: np.ndarray) -> np.ndarray:
         # Create matted image (cropped image with alpha channel for transparency)
        if cropped_mask is None:
            return cropped_image  # (H,W,3)

        mask = (cropped_mask.astype(np.float32) / 255.0)[..., None]  # (H,W,1)
        bg = np.ones_like(cropped_image, dtype=np.float32) * 255.0   # white background
        fg = cropped_image.astype(np.float32)

        comp = fg * mask + bg * (1.0 - mask)
        return comp.astype(np.uint8)  # (H,W,3)
    
    def estimate_rotation_render_compare(self, mesh: Mesh3D, 
                                       detected_object: DetectedObject,
                                       output_dir: Path,
                                       debug: bool = False) -> np.ndarray:
        """
        Estimate object rotation using render-and-compare approach
        
        Args:
            mesh: 3D mesh of the object
            detected_object: Detected object with cropped image
            output_dir: Directory to save intermediate results
            debug: If True, print debug info about rotation matrices
            
        Returns:
            3x3 rotation matrix R such that X_cam = R @ X_obj
            (column-vector convention, MoGe/OpenCV camera coords: +X right, +Y down, +Z forward)
        """
        if detected_object.cropped_image is None:
            print("Warning: No cropped image available for render-compare")
            return np.eye(3)
        
        print(f"Estimating rotation for object {detected_object.id} using render-and-compare ({self.backend} backend)...")
        print(f"Using OpenCV renderer (MoGe-compatible coordinates)")
        
        # Create output directory for this object
        render_dir = output_dir / "render_and_compare" / f"obj_{detected_object.id}"
        render_dir.mkdir(exist_ok=True, parents=True)
        
        try:
            # Use matted image for better matching
            matted_image = self._create_matted_image(detected_object.cropped_image, detected_object.cropped_mask)

            # Save matted image for debugging
            matted_image_path = render_dir / "matted_image.png"
            cv2.imwrite(str(matted_image_path), cv2.cvtColor(matted_image, cv2.COLOR_RGB2BGR))
            print(f"Saved matted image to: {matted_image_path}")
            
            # Orient-Anything: direct angle prediction, no rendering needed!
            if self.backend == "orient_anything":
                pred_elevation, pred_azimuth, pred_roll, confidence = self.predict_orientation_orient_anything(matted_image)
                
                # Directly build rotation matrix from predicted angles (no quantization)
                rotation_matrix = self.get_rotation_from_angles(pred_elevation, pred_azimuth, pred_roll)
                
                # Apply B matrix correction
                theta_z = np.deg2rad(180.0)
                c_z, s_z = np.cos(theta_z), np.sin(theta_z)
                B_z = np.array([
                    [ c_z, -s_z, 0.0],
                    [ s_z,  c_z, 0.0],
                    [0.0, 0.0, 1.0]
                ], dtype=np.float32)
                rotation_matrix = (B_z @ rotation_matrix).astype(np.float32)


                # y axis rotation matrix (rotate from OpenCV camera coords to MoGe world coords)
                theta_y = np.deg2rad(180.0)
                c_y, s_y = np.cos(theta_y), np.sin(theta_y)
                B_y = np.array([
                    [ c_y, 0.0,  s_y],
                    [0.0, 1.0, 0.0],
                    [-s_y, 0.0,  c_y]
                ], dtype=np.float32)
                rotation_matrix = (B_y @ rotation_matrix).astype(np.float32)
                
                # Save results
                results = {
                    "backend": self.backend,
                    "mode": "direct_prediction",
                    "elevation": pred_elevation,
                    "azimuth": pred_azimuth,
                    "roll": pred_roll,
                    "confidence": confidence,
                    "rotation_matrix": rotation_matrix.tolist(),
                    "coordinate_system": "MoGe/OpenCV camera (X right, Y down, Z forward)"
                }
                
                with open(render_dir / "render_compare_results.json", 'w') as f:
                    import json
                    json.dump(results, f, indent=2)
                
                print(f"Orient-Anything direct prediction: elevation={pred_elevation:.1f}°, azimuth={pred_azimuth:.1f}°, roll={pred_roll:.1f}°")
                return rotation_matrix
            
            # Orient-Anything V2: direct angle prediction, no rendering needed!
            if self.backend == "orient_anything_v2":
                pred_elevation, pred_azimuth, pred_roll, confidence = self.predict_orientation_orient_anything_v2(matted_image)
                
                # Handle alpha (confidence) value:
                # alpha=0: "单轴平面" - object has no clear front/back direction (e.g., symmetrical tree)
                #          azimuth is meaningless, we should set it to 0 or ignore it
                # alpha=1: "三轴" - object has clear orientation (e.g., car), azimuth is meaningful
                # alpha=2/4: multi-directional symmetry
                alpha = int(confidence)
                
                if alpha == 0:
                    # Object has no meaningful azimuth (axially symmetric)
                    # Set azimuth to 0 and only use elevation/roll
                    print(f"Warning: alpha=0 (axially symmetric object), azimuth prediction is unreliable. Setting azimuth=0.")
                    adjusted_azimuth = 0.0
                else:
                    # OA2's coordinate convention may have a 180° azimuth offset compared to our MoGe system
                    # This is because OA2 defines azimuth=0 as front-facing, while our system may differ.
                    # Add 180° to convert between conventions.
                    adjusted_azimuth = (pred_azimuth) % 360.0
                
                # Use OA2's native rotation matrix formula
                # R = Rz(roll) @ Rx(elevation - π/2) @ Rz(-azimuth)
                rotation_matrix = self.get_rotation_from_angles_oa2(adjusted_azimuth, pred_elevation, pred_roll)

                # rotate 90 degrees around Z axis to convert from OA2's camera coords to MoGe world coords
                theta_z = np.deg2rad(-90.0)
                c_z, s_z = np.cos(theta_z), np.sin(theta_z)
                R_z = np.array([
                    [ c_z, -s_z, 0.0],
                    [ s_z,  c_z, 0.0],
                    [0.0, 0.0, 1.0]
                ], dtype=np.float32)
                rotation_matrix = (R_z @ rotation_matrix).astype(np.float32)

                # rotate 180 degrees around X axis to convert from OA2 camera coords to MoGe world coords
                theta_x = np.deg2rad(180.0)
                c_x, s_x = np.cos(theta_x), np.sin(theta_x)
                R_x = np.array([
                    [1.0, 0.0, 0.0],
                    [0.0, c_x, -s_x],
                    [0.0, s_x,  c_x]
                ], dtype=np.float32)
                rotation_matrix = (R_x @ rotation_matrix).astype(np.float32)
                
                # Save results
                results = {
                    "backend": self.backend,
                    "mode": "direct_prediction",
                    "alpha": alpha,
                    "alpha_meaning": {0: "axially_symmetric", 1: "three_axis", 2: "two_direction", 4: "four_direction"}.get(alpha, "unknown"),
                    "elevation": pred_elevation,
                    "azimuth_raw": pred_azimuth,
                    "azimuth_adjusted": adjusted_azimuth,
                    "roll": pred_roll,
                    "rotation_matrix": rotation_matrix.tolist(),
                    "coordinate_system": "OA2 native (StarMap convention)"
                }
                
                with open(render_dir / "render_compare_results.json", 'w') as f:
                    import json
                    json.dump(results, f, indent=2)
                
                print(f"Orient-Anything V2 prediction: elevation={pred_elevation:.1f}°, azimuth={pred_azimuth:.1f}° (adjusted={adjusted_azimuth:.1f}°), roll={pred_roll:.1f}° (alpha={alpha})")
                return rotation_matrix
            
            # For CLIP/Qwen: render all views for comparison
            rendered_paths = self.render_all_views(mesh, render_dir.absolute(), renderer="opencv")
            
            if not rendered_paths:
                print("Warning: No views were rendered successfully")
                return np.eye(3)
            
            # Query for best match using selected backend
            if self.backend == "clip":
                best_index = self.query_best_orientation_clip(rendered_paths, matted_image)
                
                # Create comparison grid for visualization (optional for CLIP)
                grid_path = render_dir / "comparison_grid.png"
                grid_image = self.create_comparison_grid(rendered_paths, str(grid_path))
            else:  # qwen backend
                # Create comparison grid
                grid_path = render_dir / "comparison_grid.png"
                grid_image = self.create_comparison_grid(rendered_paths, str(grid_path))
                
                # Query Qwen-VL for best match
                best_index = self.query_best_orientation(grid_image, matted_image)
            
            # Get rotation matrix from selected index (with debug flag)
            # no debug needed here
            # rotation_matrix = self.get_rotation_from_index(best_index)
            # edit here: rotate 90 degrees around Z axis to convert from OpenCV camera coords to MoGe world coords
            rotation_matrix = self.get_rotation_from_index(best_index)
                        
            # Calculate elevation, azimuth, roll from best index
            views_per_elevation = self.num_azimuths * self.num_rolls
            elev_idx = best_index // views_per_elevation
            remainder = best_index % views_per_elevation
            azim_idx = remainder // self.num_rolls
            roll_idx = remainder % self.num_rolls
            
            # Save results
            results = {
                "backend": self.backend,
                "renderer": "opencv",
                "best_view_index": best_index,
                "elevation": self.elevations[elev_idx],
                "azimuth": self.azimuths[azim_idx],
                "roll": self.rolls[roll_idx],
                "rotation_matrix": rotation_matrix.tolist(),
                "rendered_views": len(rendered_paths),
                "coordinate_system": "MoGe/OpenCV camera (X right, Y down, Z forward)"
            }
            
            with open(render_dir / "render_compare_results.json", 'w') as f:
                import json
                json.dump(results, f, indent=2)
            
            # Copy the best matching view image for easy access
            if best_index < len(rendered_paths) and os.path.exists(rendered_paths[best_index]):
                import shutil
                best_view_copy = render_dir / "best_match_view.png"
                shutil.copy(rendered_paths[best_index], best_view_copy)
                print(f"Best matching view copied to: {best_view_copy.name}")
            
            print(f"Render-and-compare complete. Selected view {best_index} (elevation={results['elevation']}°, azimuth={results['azimuth']}°, roll={results['roll']}°)")
            return rotation_matrix
            
        except Exception as e:
            print(f"Error in render-and-compare: {e}")
            import traceback
            traceback.print_exc()
            return np.eye(3)
    
