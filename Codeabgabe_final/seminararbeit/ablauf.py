"""Run the study with local inputs and export the manuscript's analysis outputs."""

import json

from seminararbeit.pfade import ROOT, ZEITVERGLEICH, sha256


def verify_snapshot():
    """Verify the frozen observations and bootstrap checkpoints before analysis."""
    manifest = json.loads((ROOT / 'daten/study_snapshot.json').read_text(encoding='utf-8'))
    for category in ('raw_data', 'bootstrap_checkpoints'):
        for relative, expected in manifest[category].items():
            path = ROOT / relative
            if not path.is_file() or sha256(path) != expected:
                raise RuntimeError(f'Missing or altered study input: {relative}. Extract a fresh copy of the archive.')


def reproduce(workers):
    """Rebuild the samples and point estimates, then evaluate the bootstrap draws."""
    from seminararbeit.historisch import schaetzung as historical
    from seminararbeit.robustheit import henry_hub, lastgrenzen, ohne_q4_2021
    from seminararbeit.zeitvergleich import schaetzung as comparison

    verify_snapshot()
    parallel = ['--workers', str(workers)]
    comparison.main(['points'])
    comparison.main(['bootstrap', *parallel])
    lastgrenzen.main(['run', *parallel])
    henry_hub.main(['run', *parallel])
    ohne_q4_2021.main(['run', *parallel])
    historical.main(['points'])
    historical.main(['bootstrap', *parallel])
    historical.main(['robustness', *parallel])


def export(figure_format):
    """Write the manuscript tables and figures from local study results."""
    import matplotlib

    from seminararbeit.deskription import anhang, markt
    from seminararbeit.deskription.grundlagen import FIGURES
    from seminararbeit.historisch import datenabgleich
    from seminararbeit.tables import export_tables
    from seminararbeit.zeitvergleich.plots import plot_manuscript_contrasts

    result_path = ZEITVERGLEICH / 'ergebnisse/zeitvergleich_ergebnisse.json'
    if not result_path.is_file():
        raise SystemExit('Run python -m seminararbeit reproduce before exporting.')
    results = json.loads(result_path.read_text(encoding='utf-8'))
    settings = {'savefig.format': figure_format, 'svg.hashsalt': 'seminar-paper'}
    with matplotlib.rc_context(settings):
        markt.main()
    with matplotlib.rc_context(settings):
        for target in ('median', 'spread'):
            plot_manuscript_contrasts(results, target, FIGURES)
    anhang.main()
    datenabgleich.main()
    export_tables(results)
    print(f'Exported manuscript tables and {figure_format.upper()} figures to outputs/.')
