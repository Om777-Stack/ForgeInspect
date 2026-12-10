"""Adds a "Detailed analysis" panel to ForgeInspect's Capture mode. forgeinspect_app.py stays
unchanged: run_detail.py imports the app, calls install(), then starts it.

The side panel gets:
  - a switch, "Run automatically after Capture" (on by default)
  - a Sensitivity menu: Low / Normal / High (High finds more boxes, and more false ones)
  - a "Run detailed analysis (D)" button
  - an "Open detailed preview" button, which appears when the analysis finishes
The analysis runs in a background thread on the captured frame. It loads its own copy of the
model, so the live view and the live detector keep running.
Results go to demo_captures\\detailed\\<time>-detailed.png and .csv
"""
import os
import threading

import customtkinter as ctk

import detail_analysis as da

SENS = {"Low": 0.7, "Normal": 1.0, "High": 1.4}
_MODEL = {"m": None, "tried": False}
_LOCK = threading.Lock()


def _get_model(fa):
    with _LOCK:
        if not _MODEL["tried"]:
            _MODEL["tried"] = True
            try:
                _MODEL["m"] = fa.YOLO(fa.MODEL_PATH)
            except Exception:
                _MODEL["m"] = None
        return _MODEL["m"]


def _worker(app, fa, frame, zone, name, sens, names, data_id):
    try:
        model = _get_model(fa)
        res = da.analyze(frame, zone, model=model, device=app.det.device, names=names, sens=sens)
        png, csv_path = da.save(frame, res, os.path.join(fa.DEMO_DIR, "detailed"), name, names)
        out = {"ok": True, "png": png, "csv": csv_path, "text": da.summary_text(res), "data_id": data_id}
    except Exception as e:
        out = {"ok": False, "text": "Detailed analysis failed: " + str(e)[:90], "data_id": data_id}
    app.dt["result"] = out          # read by poll() in the UI thread


def _start(app, fa, data):
    dt = app.dt
    if dt["busy"]:
        return False
    dt["busy"] = True
    dt["result"] = None
    app.detail_lbl.configure(text="Running detailed analysis ...", text_color=fa.ACCENT)
    args = (app, fa, data["clean"].copy(), data["zone"], fa.timestamp(), SENS[app.detail_sens.get()],
            dict(app.names), id(data))
    threading.Thread(target=_worker, args=args, daemon=True).start()
    return True


def _poll(app, fa):
    dt = app.dt
    r = dt["result"]
    if r is not None:
        dt["result"], dt["busy"] = None, False
        current = dt["data"] is not None and r["data_id"] == id(dt["data"])
        if current and r["ok"]:
            dt["last"] = r
            app.detail_lbl.configure(text=r["text"], text_color=fa.GOOD)
            if not dt["open_shown"]:
                app.detail_open.pack(fill="x", padx=12, pady=(0, 4))
                dt["open_shown"] = True
            app.notify("Detailed analysis ready")
        elif current:
            app.detail_lbl.configure(text=r["text"], text_color=fa.BAD)
    if dt["queued"] and not dt["busy"] and dt["data"] is not None:
        dt["queued"] = False
        _start(app, fa, dt["data"])
    want = "normal" if (dt["data"] is not None and not dt["busy"]) else "disabled"
    if app.detail_btn.cget("state") != want:
        app.detail_btn.configure(state=want)


def install(fa):
    App = fa.App
    orig_build, orig_capture, orig_tick = App.build_mode_panels, App.do_capture, App.tick

    def build_mode_panels(self, side):
        orig_build(self, side)
        self.dt = {"busy": False, "result": None, "data": None, "last": None, "queued": False, "open_shown": False}
        p = self.panels["Capture"]
        box = ctk.CTkFrame(p, fg_color="transparent")
        box.pack(fill="x", after=self.cap_slot)
        ctk.CTkLabel(box, text="DETAILED ANALYSIS (backend, slower)", text_color=fa.MUTED,
                     font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=12, pady=(6, 2))
        self.detail_auto = ctk.CTkSwitch(box, text="Run automatically after Capture")
        self.detail_auto.select()
        self.detail_auto.pack(anchor="w", padx=12, pady=(0, 4))
        row = ctk.CTkFrame(box, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(row, text="Sensitivity", text_color=fa.MUTED, font=ctk.CTkFont(size=12)).pack(side="left")
        self.detail_sens = ctk.CTkOptionMenu(row, values=list(SENS), width=110)
        self.detail_sens.set("Normal")
        self.detail_sens.pack(side="right")
        self.detail_btn = ctk.CTkButton(box, text="Run detailed analysis   (D)", height=34, fg_color="#0e7490",
                                        hover_color="#0891b2", font=ctk.CTkFont(size=14, weight="bold"),
                                        state="disabled", command=lambda: self.detail_run())
        self.detail_btn.pack(fill="x", padx=12, pady=(0, 4))
        self.detail_open = ctk.CTkButton(box, text="Open detailed preview", height=34, fg_color="#7c3aed",
                                         hover_color="#8b5cf6", font=ctk.CTkFont(size=14, weight="bold"),
                                         command=lambda: self.detail_show())
        self.detail_lbl = ctk.CTkLabel(box, text="", text_color=fa.MUTED, font=ctk.CTkFont(size=12),
                                       wraplength=250, justify="left")
        self.detail_lbl.pack(anchor="w", padx=12, pady=(0, 6))
        for k in ("d", "D"):
            self.bind("<KeyPress-%s>" % k, lambda e: self.detail_key())

    def do_capture(self):
        before = self.frozen
        orig_capture(self)
        if self.frozen is not None and self.frozen is not before:
            dt = self.dt
            dt["data"], dt["last"] = self.frozen, None
            if dt["open_shown"]:
                self.detail_open.pack_forget()
                dt["open_shown"] = False
            self.detail_lbl.configure(text="")
            if self.detail_auto.get():
                if dt["busy"]:
                    dt["queued"] = True
                else:
                    _start(self, fa, self.frozen)

    def tick(self):
        try:
            _poll(self, fa)
        except Exception as e:
            print("detailed analysis UI:", e)
        orig_tick(self)

    def detail_run(self):
        dt = self.dt
        if dt["data"] is None:
            self.notify("Capture a frame first (P)", fa.BAD)
        elif not _start(self, fa, dt["data"]):
            self.notify("Detailed analysis is still running", fa.BAD)

    def detail_show(self):
        r = self.dt["last"]
        if r is None:
            self.notify("No detailed result yet", fa.BAD)
        else:
            self.show_report(r["png"])

    def detail_key(self):
        if self.typing():
            return
        if self.mode != "Capture":
            self.notify("D works in Capture mode", fa.BAD)
        else:
            self.detail_run()

    App.build_mode_panels, App.do_capture, App.tick = build_mode_panels, do_capture, tick
    App.detail_run, App.detail_show, App.detail_key = detail_run, detail_show, detail_key
