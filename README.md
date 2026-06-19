# CCS Cohort 2 Living Lab Project

**Sanity checks:**
1. Ensure jetson is on; `python3 --version` is 3.10+; `ping 130.159.31.108` (or alternative IP) reaches pump server; `pylonviewer` works for Basler camera.
2. Jetson YOLO inference server is running

**Install:**
```bash
cd ~/ccs_platform
python3 -m venv ~/venvs/ccs
source ~/venvs/ccs/bin/activate
pip install -r requirements.txt
```

**Configure:**
1. Edit `config.yaml` accordingly.
2. Export pump api token: `export CCSP_PUMP_API_TOKEN='paste-the-token-here'`

**Run:**
```bash
python -m ccs.main --config config.yaml
```

