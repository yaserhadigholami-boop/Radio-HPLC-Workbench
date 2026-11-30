# Radio-HPLC Workbench — Streamlit contrast fix

This package applies a presentation-only accessibility/contrast patch to the supplied Radio-HPLC Workbench source.

## What changed

- Forces Streamlit's app theme to the dark navy palette via `.streamlit/config.toml`.
- Applies high-contrast near-white text to all heading levels (`h1`–`h6`) and Streamlit heading containers.
- Forces nested heading spans/emphasis to inherit the same readable colour.
- Keeps the existing teal/cyan navigation tabs, chart styling, analytical calculations, data import, peak detection, integration, batch preparation, chromatographic exploration and exports unchanged.
- Includes a root-level `requirements.txt` for Streamlit Community Cloud.

## Streamlit Community Cloud

1. Extract this ZIP.
2. Copy the contents into the root of your GitHub repository, preserving the `.streamlit/config.toml` folder.
3. Commit and push the changes.
4. In Streamlit Cloud, reboot the app (or wait for the repository update to deploy).
5. Confirm the app entry point is `radiohplc_app.py`.

## Local run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run radiohplc_app.py
```

This is a research-use prototype. Confirm local analytical methods, peak identity, activity measurements and QC procedures independently.
