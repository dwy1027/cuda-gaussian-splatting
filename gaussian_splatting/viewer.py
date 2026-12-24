"""Interactive viewers: HTTP orbit viewer and optional GLFW window."""

from __future__ import annotations

import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image

from gaussian_splatting.camera import Camera, look_at_opencv
from gaussian_splatting.offline_render import load_model_from_ply
from gaussian_splatting.render_api import render


VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>3DGS viewer</title>
  <style>
    body { margin: 0; background: #111; color: #eee; font-family: sans-serif; }
    #hud { position: absolute; left: 12px; top: 12px; }
    canvas { display: block; margin: 0 auto; background: #000; }
  </style>
</head>
<body>
  <div id="hud">Drag to orbit, wheel to zoom</div>
  <canvas id="c" width="512" height="512"></canvas>
  <script>
    const canvas = document.getElementById('c');
    const ctx = canvas.getContext('2d');
    let az = 0.4, el = 0.35, radius = 2.4;
    let dragging = false, lx = 0, ly = 0;
    function draw() {
      const url = `/frame?az=${az}&el=${el}&radius=${radius}&w=${canvas.width}&h=${canvas.height}`;
      const img = new Image();
      img.onload = () => ctx.drawImage(img, 0, 0);
      img.src = url;
    }
    canvas.addEventListener('mousedown', e => { dragging = true; lx = e.clientX; ly = e.clientY; });
    window.addEventListener('mouseup', () => dragging = false);
    window.addEventListener('mousemove', e => {
      if (!dragging) return;
      az += (e.clientX - lx) * 0.01;
      el = Math.max(-1.2, Math.min(1.2, el + (e.clientY - ly) * 0.01));
      lx = e.clientX; ly = e.clientY;
      draw();
    });
    canvas.addEventListener('wheel', e => {
      radius = Math.max(0.6, Math.min(8.0, radius + e.deltaY * 0.002));
      draw();
    });
    draw();
  </script>
</body>
</html>
"""


def _camera_from_orbit(az: float, el: float, radius: float, width: int, height: int) -> Camera:
    eye = np.array(
        [
            radius * np.cos(el) * np.cos(az),
            radius * np.sin(el),
            radius * np.cos(el) * np.sin(az),
        ],
        dtype=np.float64,
    )
    R, t = look_at_opencv(eye, np.zeros(3), up=np.array([0.0, 1.0, 0.0]))
    fx = 0.9 * width
    return Camera(
        width=width,
        height=height,
        fx=fx,
        fy=fx,
        cx=width * 0.5,
        cy=height * 0.5,
        R=R,
        t=t,
    )


def run_http_viewer(ply_path: str, host: str = "127.0.0.1", port: int = 8765, device: str = "cpu") -> None:
    model = load_model_from_ply(ply_path, device=device)
    bg = torch.zeros(3, device=model.means.device)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = VIEWER_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/frame":
                qs = parse_qs(parsed.query)
                az = float(qs.get("az", ["0.4"])[0])
                el = float(qs.get("el", ["0.35"])[0])
                radius = float(qs.get("radius", ["2.4"])[0])
                width = int(qs.get("w", ["512"])[0])
                height = int(qs.get("h", ["512"])[0])
                cam = _camera_from_orbit(az, el, radius, width, height)
                with torch.no_grad():
                    img = render(model, cam.to_torch(model.means.device), bg=bg).image.clamp(0, 1)
                arr = (img.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="PNG")
                data = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Viewer running at http://{host}:{port}")
    server.serve_forever()


def run_glfw_viewer(ply_path: str, width: int = 800, height: int = 800, device: str = "cpu") -> None:
    try:
        import glfw
        from OpenGL import GL
    except ImportError as exc:
        raise SystemExit(
            "GLFW/OpenGL viewer requires glfw and PyOpenGL. "
            "Install with: pip install glfw PyOpenGL"
        ) from exc

    if not glfw.init():
        raise SystemExit("Failed to initialize GLFW")
    window = glfw.create_window(width, height, "3DGS viewer", None, None)
    if not window:
        glfw.terminate()
        raise SystemExit("Failed to create GLFW window")
    glfw.make_context_current(window)

    model = load_model_from_ply(ply_path, device=device)
    bg = torch.zeros(3, device=model.means.device)
    state = {"az": 0.4, "el": 0.35, "radius": 2.4, "drag": False, "lx": 0.0, "ly": 0.0}

    def on_mouse(win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            state["drag"] = action == glfw.PRESS
            state["lx"], state["ly"] = glfw.get_cursor_pos(win)

    def on_cursor(win, x, y):
        if not state["drag"]:
            return
        state["az"] += (x - state["lx"]) * 0.01
        state["el"] = max(-1.2, min(1.2, state["el"] + (y - state["ly"]) * 0.01))
        state["lx"], state["ly"] = x, y

    def on_scroll(win, xoff, yoff):
        state["radius"] = max(0.6, min(8.0, state["radius"] - yoff * 0.1))

    glfw.set_mouse_button_callback(window, on_mouse)
    glfw.set_cursor_pos_callback(window, on_cursor)
    glfw.set_scroll_callback(window, on_scroll)

    tex = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)

    while not glfw.window_should_close(window):
        fb_w, fb_h = glfw.get_framebuffer_size(window)
        cam = _camera_from_orbit(state["az"], state["el"], state["radius"], fb_w, fb_h)
        with torch.no_grad():
            img = render(model, cam.to_torch(model.means.device), bg=bg).image.clamp(0, 1)
        arr = (img.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        GL.glViewport(0, 0, fb_w, fb_h)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_RGB, fb_w, fb_h, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, arr
        )
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glBegin(GL.GL_QUADS)
        GL.glTexCoord2f(0, 1)
        GL.glVertex2f(-1, -1)
        GL.glTexCoord2f(1, 1)
        GL.glVertex2f(1, -1)
        GL.glTexCoord2f(1, 0)
        GL.glVertex2f(1, 1)
        GL.glTexCoord2f(0, 0)
        GL.glVertex2f(-1, 1)
        GL.glEnd()
        glfw.swap_buffers(window)
        glfw.poll_events()
    glfw.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 3DGS viewer")
    parser.add_argument("--ply", required=True)
    parser.add_argument("--backend", choices=["http", "glfw"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.backend == "glfw":
        run_glfw_viewer(args.ply, device=args.device)
    else:
        run_http_viewer(args.ply, host=args.host, port=args.port, device=args.device)


if __name__ == "__main__":
    main()
