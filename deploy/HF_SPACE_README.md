---
title: DefectScope
emoji: 🔬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# DefectScope

Bulk STEM image → candidate 3D structure → SIREN defect analysis.

This Space is a public demo of the DefectScope v0.1 vertical slice. It accepts a
STEM image and a candidate 3D CIF/POSCAR/VASP file. Use **加载示例并运行** to run
the bundled synthetic bulk demo.

The app runs CPU-only. A first request may be slow while the Space wakes and
the reconstruction/SIREN stages run.
