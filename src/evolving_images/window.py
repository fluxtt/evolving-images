"""A window for the GPU evolution: choose a photo, set the sliders, start, see the result."""

import io
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np
import warp as wp
from PIL import Image, ImageOps

from evolving_images import SIZE, gpu_evolve, save_gif
from evolving_images.gpu_fast import DEVICE, draw_one

OUTPUT_FOLDER = Path("results/window")
VIEW_SIZE = (384, 384)
GIF_FRAMES = 100

# Name in the code, text in the window, lowest, highest, step, first value
SLIDERS = [
    ("start_triangles", "Triangles at the start", 10, 500, 10, gpu_evolve.START_TRIANGLES),
    ("final_triangles", "Triangles at the end", 10, 500, 10, gpu_evolve.FINAL_TRIANGLES),
    ("generations", "Generations", 1000, 100000, 1000, gpu_evolve.GENERATIONS),
    ("children", "Children in each generation", 10, 500, 10, gpu_evolve.CHILDREN),
    ("seed", "Random seed", 0, 100, 1, gpu_evolve.SEED),
]


def open_target(path):
    """Load any picture as a small square. The long sides are cut off."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)  # phone photos can be stored on their side
        if image.has_transparency_data:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        return ImageOps.fit(image.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)


def output_path(target_path):
    """Make a new file name without an ending, so no earlier result is lost."""
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    return OUTPUT_FOLDER / f"{Path(target_path).stem}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"


class Window:
    def __init__(self, root):
        self.root = root
        self.target = None
        self.target_path = None
        self.worker = None
        self.stop = threading.Event()
        self.closing = False
        # Only the main thread may change the window. The evolution thread puts
        # messages in this queue, and check_messages reads them.
        self.messages = queue.Queue()

        root.title("Evolving Images")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        self.build_settings()
        self.build_results()
        self.check_messages()

    def build_settings(self):
        panel = ttk.Frame(self.root, padding=12)
        panel.grid(row=0, column=0, sticky="ns")
        self.inputs = []

        choose = ttk.Button(panel, text="Choose target image...", command=self.choose_target)
        choose.pack(fill="x", pady=(0, 12))
        self.inputs.append(choose)

        self.values = {}
        for name, text, lowest, highest, step, first in SLIDERS:
            self.add_slider(panel, name, text, lowest, highest, step, first)

        self.save_image = tk.BooleanVar(self.root, value=True)
        self.save_animation = tk.BooleanVar(self.root, value=False)
        for text, variable in [("Save final image (PNG)", self.save_image), ("Save GIF", self.save_animation)]:
            box = ttk.Checkbutton(panel, text=text, variable=variable)
            box.pack(anchor="w", pady=2)
            self.inputs.append(box)

        self.start_button = ttk.Button(panel, text="Start", command=self.start, state="disabled")
        self.start_button.pack(fill="x", pady=(12, 4))
        self.stop_button = ttk.Button(panel, text="Stop and keep result", command=self.stop.set, state="disabled")
        self.stop_button.pack(fill="x")

    def add_slider(self, panel, name, text, lowest, highest, step, first):
        value = tk.IntVar(self.root, value=first)
        self.values[name] = value

        line = ttk.Frame(panel)
        line.pack(fill="x")
        ttk.Label(line, text=text).pack(side="left")
        ttk.Label(line, textvariable=value).pack(side="right")

        def moved(position):
            value.set(round(float(position) / step) * step)

        slider = ttk.Scale(panel, from_=lowest, to=highest, value=first, length=260, command=moved)
        slider.pack(fill="x", pady=(0, 12))
        self.inputs.append(slider)

    def build_results(self):
        panel = ttk.Frame(self.root, padding=(0, 12, 12, 12))
        panel.grid(row=0, column=1, sticky="nsew")
        panel.columnconfigure((0, 1), weight=1)
        panel.rowconfigure(2, weight=1)

        _, self.target_view = self.add_view(panel, 0, "Target")
        self.result_title, self.result_view = self.add_view(panel, 1, "Result")

        self.log_box = ScrolledText(panel, height=12, width=80, state="disabled", font="TkFixedFont")
        self.log_box.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(12, 0))

    def add_view(self, panel, column, title):
        label = ttk.Label(panel, text=title)
        label.grid(row=0, column=column)
        view = ttk.Label(panel)
        view.grid(row=1, column=column, padx=6)
        self.show(view, Image.new("RGB", SIZE, "#d0d0d0"))
        return label, view

    def show(self, view, picture):
        png = io.BytesIO()
        picture.resize(VIEW_SIZE, Image.Resampling.NEAREST).save(png, "PNG")
        photo = tk.PhotoImage(master=self.root, data=png.getvalue())
        view.configure(image=photo)
        view.photo = photo  # without this line, Python deletes the picture

    def write_log(self, text):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def choose_target(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Choose target image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.gif"), ("All files", "*.*")],
        )
        if path:
            self.use_target(path)

    def use_target(self, path):
        try:
            self.target = open_target(path)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            messagebox.showerror("Cannot open image", str(error), parent=self.root)
            return
        self.target_path = path
        self.show(self.target_view, self.target)
        self.start_button.state(["!disabled"])
        self.write_log(f"Target: {path}")

    def start(self):
        settings = {name: value.get() for name, value in self.values.items()}
        if settings["start_triangles"] > settings["final_triangles"]:
            messagebox.showerror(
                "Check the triangles",
                "Triangles at the start must not be more than triangles at the end.",
                parent=self.root,
            )
            return

        self.stop.clear()
        self.set_running(True)
        self.show(self.result_view, Image.new("RGB", SIZE, "#d0d0d0"))
        self.result_title.configure(text="Current result")
        self.write_log("\nStarted: " + ", ".join(f"{name} {value}" for name, value in settings.items()))
        self.worker = threading.Thread(
            target=self.run,
            args=(self.target, self.target_path, settings, self.save_image.get(), self.save_animation.get()),
            daemon=True,
        )
        self.worker.start()

    def set_running(self, running):
        for widget in [*self.inputs, self.start_button]:
            widget.state(["disabled" if running else "!disabled"])
        self.stop_button.state(["!disabled" if running else "disabled"])

    def run(self, target, target_path, settings, save_image, save_animation):
        """The evolution thread. It must not touch the window, only the queue."""

        def log(text):
            self.messages.put(("log", text))

        try:
            if DEVICE == "cuda" and not wp.is_cuda_available():
                raise RuntimeError("Warp cannot find an NVIDIA GPU. Check the graphics driver.")
            log("Preparing the GPU. The first run can take longer.")
            triangles, score, frames = gpu_evolve.evolve(
                np.asarray(target),
                **settings,
                log=log,
                show=lambda picture: self.messages.put(("current", picture)),
                frame_count=GIF_FRAMES if save_animation else 0,
                should_stop=self.stop.is_set,
            )
            if self.closing:
                return

            picture = draw_one(triangles)
            log(f"{'Stopped' if self.stop.is_set() else 'Finished'}. Final score: {score:.0f} (lower is better)")
            self.messages.put(("result", picture))

            path = output_path(target_path)
            if save_image:
                picture.save(f"{path}.png")
                log(f"Saved {path}.png")
            if save_animation:
                save_gif(frames, f"{path}.gif")
                log(f"Saved {path}.gif")
        except Exception as error:  # show every problem in the window, not only in the terminal
            log(f"Error: {error}")
        finally:
            self.messages.put(("done", None))

    def check_messages(self):
        while not self.messages.empty():
            kind, content = self.messages.get()
            if kind == "log":
                self.write_log(content)
            elif kind == "current":
                self.show(self.result_view, content)
            elif kind == "result":
                self.result_title.configure(text="Final result")
                self.show(self.result_view, content)
            elif kind == "done":
                self.set_running(False)

        if self.closing and not self.worker.is_alive():
            self.root.destroy()
        else:
            self.root.after(100, self.check_messages)

    def close(self):
        """Stop the evolution first, then close. A closed run saves nothing."""
        if self.worker and self.worker.is_alive():
            self.closing = True
            self.stop.set()
        else:
            self.root.destroy()


def main():
    if sys.platform == "win32":
        # Without this, Windows makes the window blurry on a scaled screen
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    Window(root)
    root.mainloop()


if __name__ == "__main__":
    main()
