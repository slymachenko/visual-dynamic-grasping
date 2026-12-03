# visual-dynamic-grasping

Real-time dynamic grasping of moving objects using a FANUC robot arm and a fixed overhead vision camera.

## Setup

```bash
cp .env.example .env  # set FANUC_IP, optionally DATA_DIR
pip install -e .
python scripts/calibrate_intrinsics.py
python scripts/calibrate_extrinsics.py
python scripts/make_templates.py  # needs data/images/bg.bmp and data/images/<object>/*.bmp
python scripts/run_task.py [--offline]
```

> [!NOTE]
> In order to access FANUC robot via Ethernet, a fixed IP should be set for the ethernet card.
> An adress should be under the same subnet mask: 255.255.255.0
