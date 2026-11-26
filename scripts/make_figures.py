"""
make_figures.py - save the report's figures and this project's charts as PNGs.

Writes 200-dpi PNGs to results/figures/ (ready to paste into slides):

  Author-reported (from the papers, NOT measured here)
    fig1_pipeline.png                 Figure 1 - system pipeline diagram
    fig2_reported_fad_ratings.png     Figure 2 - FAD and OVL/REL from Table 2

  Measured in this project (from results/metrics.json and samples/)
    measured_overview.png             CLAP score, diversity, generation time
    measured_clap_by_genre.png        CLAP score per genre
    measured_bias_check.png           Indian vs Western prompts
    measured_bandwidth_spectrum.png   average spectrum, energy above 8 kHz
    measured_hum_to_music_chroma.png  input vs output chromagram
    measured_listening_test.png       blind test OVL/REL (only once ratings exist)

    python scripts/make_figures.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src import figures, samples_db  # noqa: E402


def save(fig, name):
    if fig is None:
        print(f"  skipped {name} (no data yet)")
        return
    path = figures.save(fig, name)
    print(f"  wrote {path.relative_to(config.ROOT_DIR)}")


def main():
    print("Author-reported figures:")
    save(figures.figure1_pipeline(), "fig1_pipeline.png")
    save(figures.figure2_reported(), "fig2_reported_fad_ratings.png")

    metrics = figures.load_metrics()
    entries = samples_db.load_metadata()
    if metrics is None:
        print("No results/metrics.json yet - run `python scripts/evaluate.py` for the measured charts.")
        return
    print("Measured in this project:")
    save(figures.measured_overview(metrics), "measured_overview.png")
    save(figures.measured_clap_by_genre(metrics), "measured_clap_by_genre.png")
    save(figures.measured_bias_check(metrics), "measured_bias_check.png")
    save(figures.measured_bandwidth(entries), "measured_bandwidth_spectrum.png")
    save(figures.measured_hum_chroma(entries), "measured_hum_to_music_chroma.png")
    save(figures.measured_listening_test(), "measured_listening_test.png")


if __name__ == "__main__":
    main()
