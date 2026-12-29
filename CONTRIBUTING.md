# Contributing

Bug reports and fixes are welcome.

## Report a problem
Open an issue with:
- your OS, Python version and GPU (or CPU)
- the command you ran and the full error
- a sample image, only if you have the right to share it

Results on real steel photos are especially useful, including failures.

## Send a change
1. Fork the repo and create a branch.
2. `pip install -r requirements.txt pytest`
3. Make your change and run `python -m pytest tests`.
4. Open a pull request that says what changed and how you checked it.

If you change the model, report precision, recall, mAP50 and mAP50-95 on the split in `splits/`.

Do not commit the NEU-DET dataset. Contributions are licensed under AGPL-3.0.
