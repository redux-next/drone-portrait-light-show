# Drone Portrait Light Show

### Transforming a Photograph into a Cinematic 3D Drone Light Show

A Python-powered visual project that transforms a reference photograph into a cinematic aerial light-show formation using thousands of individually positioned miniature quadcopter drones.

The objective is to recreate the recognizable structure, silhouette, facial features, and tonal composition of a portrait using **only illuminated 3D drones**—not by displaying, overlaying, or compositing the original photograph.

---

## Overview

Drone Portrait Light Show is an experimental computer-graphics project combining computer vision, image processing, 3D rendering, and procedural animation.

A reference photograph is analyzed to extract its subject, silhouette, edges, and tonal information. This information is then converted into thousands of individual drone positions. Each drone flies into its assigned position and contributes to the overall portrait formation.

The final result is intended to resemble a professional nighttime drone light show.

### Core Concept

**One photograph. Thousands of drones. One illuminated portrait.**

The original photograph acts exclusively as a hidden computational reference. It must never appear in the rendered video.

---

## Features

### 1. Intelligent Portrait Processing

- Subject segmentation using OpenCV.
- Foreground and background separation.
- Silhouette extraction.
- Edge and facial-detail preservation.
- Contrast and brightness analysis.
- Adaptive drone-position generation.
- Target distribution based on important image regions.

### 2. Individual Drone Generation

Every visible unit should represent a miniature quadcopter drone, featuring:

- Central drone body.
- Four arms.
- Four rotor or propeller assemblies.
- Individual LED lighting.
- Three-dimensional positioning.
- Independent movement and animation.

Drones should be recognizable as physical flying objects rather than simple glowing dots.

### 3. 3D Rendering and Animation

The intended rendering approach uses a genuine 3D scene, preferably Blender with Python automation or another suitable 3D rendering solution.

The scene should support:

- Three-dimensional drone geometry.
- Individual drone transformations.
- Depth-aware positioning.
- Realistic lighting.
- Shadows and reflections where appropriate.
- Camera movement.
- Cinematic depth and composition.
- Smooth animation.

A 2D rendering fallback may be provided for preview purposes, but it must not be represented as a physically realistic 3D implementation.

### 4. Cinematic Drone Formation

The animation follows a structured sequence:

| Stage | Description |
|---|---|
| Arrival | Drones enter the scene from different directions. |
| Assembly | Individual drones move toward their assigned positions. |
| Formation | The drones gradually construct the portrait. |
| Hold | The completed portrait remains visible for at least 3 seconds. |
| Camera movement | A subtle cinematic camera movement adds depth. |
| Ending | The formation fades or transitions out smoothly. |

### 5. Premium Visual Direction

The project follows a restrained cinematic aesthetic:

- Deep navy and black backgrounds.
- Cool-white and subtle blue drone lighting.
- Carefully controlled amber highlights.
- Balanced exposure and contrast.
- Restrained bloom and glow.
- Clear separation between individual drones.
- Minimal visual noise.
- No excessive neon or oversaturation.

The portrait must remain recognizable instead of becoming an overexposed cloud of light.

---

## Important Rendering Rule

**The final video must be constructed entirely from visible drones.**

The reference photograph is allowed only during internal image analysis.

The following techniques are strictly prohibited in the final rendered output:

- Displaying the original photograph.
- Placing the photograph behind the drones.
- Using the photograph as a texture or material.
- Compositing the original image with the drone formation.
- Using cutouts or image overlays.
- Using original photograph pixels to fill gaps between drones.

The image-processing pipeline may use source-image information to calculate drone positions, lighting values, and target coordinates. However, every visible part of the final portrait must come from rendered drone geometry and lighting.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main application and automation |
| OpenCV | Image processing and segmentation |
| NumPy | Numerical operations and position generation |
| Blender | Preferred 3D scene generation and rendering |
| Blender Python API | Procedural scene creation and animation |
| FFmpeg | Video encoding and export |
| Git | Version control |

Additional libraries may be introduced when they provide a clear technical benefit.

The exact dependencies depend on the selected rendering implementation.

---

## Project Structure

The recommended project organization is:

```text
drone-portrait-light-show/
│
├── assets/
│   └── reference/
│       └── .gitkeep
│
├── src/
│   ├── main.py
│   ├── config.py
│   │
│   ├── processing/
│   │   ├── segmentation.py
│   │   ├── edge_detection.py
│   │   ├── image_analysis.py
│   │   └── target_generation.py
│   │
│   ├── drones/
│   │   ├── drone_model.py
│   │   ├── drone_distribution.py
│   │   └── drone_animation.py
│   │
│   ├── rendering/
│   │   ├── scene.py
│   │   ├── lighting.py
│   │   ├── camera.py
│   │   └── renderer.py
│   │
│   └── utils/
│       ├── validation.py
│       └── helpers.py
│
├── output/
│   └── .gitkeep
│
├── debug/
│   └── .gitkeep
│
├── requirements.txt
├── .gitignore
└── README.md
```

The actual structure may differ depending on the implementation. Keep the code modular and avoid placing the entire rendering pipeline in one oversized script.

---

## Installation

### Requirements

- macOS, Windows, or Linux.
- Python 3.10 or newer, subject to dependency compatibility.
- NumPy.
- OpenCV.
- Blender for the preferred true 3D workflow.
- FFmpeg for optional video conversion and encoding.

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd drone-portrait-light-show
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the environment

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

If a requirements file has not yet been created, the initial computer-vision dependencies can be installed with:

```bash
pip install numpy opencv-python
```

### 5. Install Blender

Download Blender from the official website:

https://www.blender.org/download/

Blender is recommended for generating actual 3D drone models, arranging instances, animating formations, and rendering the final scene.

---

## Usage

### 1. Add a reference photograph

Place your reference photograph inside:

```text
assets/reference/
```

Supported formats should include:

- JPG / JPEG
- PNG
- WebP, where supported by the processing pipeline

Use a clear photograph with good subject separation for better segmentation.

### 2. Configure the project

Set the reference image, drone count, rendering quality, animation duration, and visual parameters in the project's configuration file.

Example configuration:

```python
CONFIG = {
    "input_image": "assets/reference/portrait.jpg",

    "output_file": "output/drone_portrait.mp4",

    "resolution": (1920, 1080),
    "fps": 24,
    "duration": 15,

    "drone_count": 4500,

    "formation_hold_seconds": 3,

    "quality": "standard",

    "background": "dark_navy",

    "enable_camera_motion": True,
    "enable_glow": True,

    "use_3d_renderer": True,
}
```

This is an illustrative configuration. Actual supported options should be defined by the implementation.

### 3. Run the application

Generate a still-frame preview (the default):

```bash
python drone_portrait.py assets/reference/portrait.jpg --mode preview
```

Render a standard MP4 after checking the preview:

```bash
python drone_portrait.py assets/reference/portrait.jpg --mode standard --render
```

Available quality modes are `preview`, `standard`, and `high`. Use `--drones`,
`--duration`, `--hold`, `--seed`, and `-o` to override output settings.

### 4. Preview before rendering

Always generate a still-frame preview before rendering the complete animation.

Check:

- Subject segmentation.
- Portrait recognizability.
- Facial detail preservation.
- Drone distribution.
- Individual drone visibility.
- Exposure and lighting.
- Background composition.

Only proceed with the full render when the preview is satisfactory.

---

## Rendering Quality Modes

The project should provide three quality modes.

| Mode | Intended use | Rendering priority |
|---|---|---|
| Preview | Fast testing | Low resolution and reduced drone count |
| Standard | Normal output | Balanced quality and performance |
| High | Final production | Full resolution, detailed geometry, improved lighting |

The number of drones and rendering settings should be adjustable based on available hardware.

For better performance, use efficient 3D instancing or geometry-based batching rather than creating thousands of unnecessarily expensive independent scene objects.

---

## Output Files

The rendering pipeline should produce the following files:

| File | Purpose |
|---|---|
| `drone_portrait.mp4` | Final cinematic drone video |
| `debug_subject_mask.png` | Extracted foreground mask |
| `debug_edges.png` | Detected subject and facial edges |
| `debug_drone_targets.png` | Generated drone target positions |
| `debug_final_frame.png` | Preview of the completed drone formation |

Generated files should be stored in the `output/` and `debug/` directories.

These diagnostic images are intended for development and quality control, not as part of the final video.

---

## Visual Quality Guidelines

The final output should meet the following standards:

### Portrait Accuracy
- The subject should be recognizable.
- Important facial structures should remain distinguishable.
- The silhouette should be clearly defined.
- Drone distribution should preserve important tonal differences.

### Drone Appearance
- Each drone should have a visible physical structure.
- The four rotor positions should be distinguishable.
- Drone lights should remain individually visible.
- Drone spacing should avoid unnecessary overlap.

### Lighting
- Avoid excessive exposure.
- Avoid oversized glow effects.
- Preserve dark areas between drones.
- Use restrained bloom.
- Maintain clear subject contrast.

### Animation
- Drone movements should appear smooth and coordinated.
- Drones should converge on their intended targets.
- The completed formation should remain stable.
- Camera movement should not distort portrait recognition.

---

## Performance Considerations

Rendering thousands of 3D drones can be computationally expensive.

Recommended optimizations:

- Use Blender instancing or Geometry Nodes.
- Reuse drone geometry.
- Avoid unnecessary mesh duplication.
- Reduce samples during preview rendering.
- Cache generated target coordinates.
- Separate image processing from rendering.
- Use lower-quality settings during development.
- Render the final output only after validating a still frame.

The rendering pipeline should support adjustable drone counts and quality presets rather than assuming that every machine can render the same scene at the same speed.

---

## Development Roadmap

- [x] Initial Python environment setup.
- [x] OpenCV and NumPy installation.
- [x] Initial portrait-processing experiments.
- [x] Initial drone-position generation.
- [ ] Improve subject segmentation.
- [ ] Improve facial-detail preservation.
- [ ] Refine drone distribution.
- [ ] Create recognizable 3D quadcopter geometry.
- [ ] Implement efficient drone instancing.
- [ ] Implement true 3D formation animation.
- [ ] Improve cinematic lighting and exposure.
- [ ] Implement camera movement.
- [ ] Add preview, standard, and high-quality modes.
- [ ] Optimize rendering for macOS.
- [ ] Validate the final drone-only output.
- [ ] Complete documentation and release.

---

## Future Improvements

Potential future additions include:

- More advanced AI-assisted subject segmentation.
- Automatic face and feature detection.
- Improved depth estimation.
- Multiple-person portrait formations.
- Custom drone color palettes.
- Multiple formation transition effects.
- More realistic rotor motion.
- Advanced camera paths.
- Procedural environments.
- Configurable music synchronization.
- Batch rendering for multiple photographs.

---

## Project Principles

1. **Drone-only visuals:** The final portrait must be made exclusively from rendered drones.
2. **True 3D:** Use actual three-dimensional drone geometry for production rendering.
3. **Recognizability first:** Facial features and the subject's silhouette matter more than decorative effects.
4. **Controlled lighting:** Individual drone lights must remain clear and distinguishable.
5. **Performance-aware:** Rendering should scale according to available hardware.
6. **Modular architecture:** Image processing, drone generation, animation, and rendering should remain separate.
7. **Honest implementation:** Clearly identify any preview-only or fallback rendering techniques.

---

## License

Choose an appropriate open-source license before publicly distributing the project. Until a license is added, all rights remain with the copyright holder.

---

## Acknowledgements

Built with Python, OpenCV, NumPy, and Blender, with the goal of exploring the intersection of computer vision, procedural 3D graphics, and cinematic drone light-show animation.

---

<p align="center">

**Drone Portrait Light Show**

*Turning pixels into positions. Positions into drones. Drones into art.*

</p>
