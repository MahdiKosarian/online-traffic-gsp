# Publishing the source on GitHub

1. Download and extract the project ZIP; open Terminal/PowerShell in its top-level folder.
2. Run `python -m pip install -r requirements.txt` and `python -m pytest` first.
3. Review the `LICENSE` and any personal information or research code before publishing.
4. Create an **empty** repository at https://github.com/new, named
   `traffic-gsp-academic-research` (do not pre-create README or license).
5. Run:

```bash
git init
git branch -M main
git add .
git commit -m "Initial academic research repository: online GCN-LSTM + optional GSP augmentation"
git remote add origin https://github.com/YOUR_USERNAME/traffic-gsp-academic-research.git
git push -u origin main
```

Replace `YOUR_USERNAME`; authenticate with a browser, credential manager or
personal access token, not your GitHub password. You can use GitHub CLI
(`gh auth login`) if installed. If Git needs identity:

```bash
git config user.name "Your Name"
git config user.email "you@example.com"
```

To publish later changes:

```bash
git add .
git commit -m "Describe your experiment update"
git push
```

Raw datasets and trained weights are `.gitignore`d; use data-sharing URLs and
provenance instead of committing licensed files. If sharing checkpoints,
consider GitHub Releases or a separate storage system, and check file size,
licensing, privacy and reproducibility requirements first.
