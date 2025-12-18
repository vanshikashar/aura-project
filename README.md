# Human Awareness Monitoring System

This project monitors **eye activity**, **face distance**, and **voice stress** in real time using:

- Python (tested on 3.13)
- OpenCV (Haar cascades)
- SoundDevice (microphone)
- Streamlit (optional web dashboard)

## Project Structure

- `src/detection/` – eye, face, voice detection modules
- `src/dashboard/` – OpenCV and Streamlit dashboards
- `src/utils/` – config and logging helpers
- `src/logs/` – CSV + text logs
- `tests/` – basic import tests

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
