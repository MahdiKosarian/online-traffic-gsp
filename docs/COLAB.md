# Running the modular code in Google Colab

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/YOUR_USERNAME/traffic-gsp-academic-research.git
%cd traffic-gsp-academic-research
!pip install -e '.[notebooks]'
```

In `configs/experiments/baseline_pemsd7_v5.yaml`, set
`dataset.prepared` to your `PeMSD7_prepared.npz` in Drive, and set
`experiment.output_dir` to a Drive folder before training. Then:

```python
!python scripts/train.py --config configs/experiments/baseline_pemsd7_v5.yaml
```

The optional `augment.py`/`extended.py` scripts also work if their YAML paths
are changed accordingly. The archived original notebooks require their own
Colab mounts and hard-coded paths; they are not the recommended execution mode.
