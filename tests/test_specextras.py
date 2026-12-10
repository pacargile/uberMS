"""
Extra labels of the spectral NN (CWC v3.0: Y, alpha_mlt): how they are
passed to ThePayne, when they are sampled, and the checks.

    pytest tests/test_specextras.py

Runs without NN files (ThePayne's genspec is replaced by a stand-in), except
the last test, which needs a v3.0 file in UBERMS_V3_SPECNN.
"""
import os

import numpy as np
import numpyro
import pytest
from jax import random
from numpyro import handlers

from uberMS import fitutils
from uberMS.priors import sample_specextras


CALLS = []


def fake_genspec(pars, outwave=None, **kw):
    """Records the pars and keywords it was given, so a test can see them."""
    CALLS.append({'pars': [float(p) for p in pars], 'kw': kw})
    return outwave, np.ones(3)


def predict(*args, **kw):
    """The call predict_spec makes to genspec."""
    fitutils.predict_spec(fake_genspec, None, *args, **kw)
    return CALLS[-1]


class FakeGM(object):
    """A GenMod after _initspecnn of a NN that takes the given extra keywords."""

    def __init__(self, extras, labels=('logt', 'logg', 'feh', 'afe', 'vmic')):
        self.specextrapars = list(extras)
        self.PP = type('PP', (), {'modpars': list(labels)})()


LABELS = [5000.0, 3.0, -0.5, 0.2]
ARGS = (10.0, 5.0, 1.5, 22500.0)          # vrad, vstar, vmic, lsf


@pytest.mark.parametrize('specmode', ['normalized', 'fluxed'])
def test_pars_are_the_same_with_and_without_extras(specmode):
    avrv = [0.3, 3.3] if specmode == 'fluxed' else [0.0, 3.1]
    kw = dict(avrv=True, specmode=specmode, Av=0.3, Rv=3.3)
    out = predict(LABELS, *ARGS, [1.0, 0.1], **kw)
    assert out['pars'] == LABELS + list(ARGS) + avrv + [1.0, 0.1]
    assert 'Y' not in out['kw'] and 'alpha_mlt' not in out['kw']
    out = predict(LABELS, *ARGS, [1.0, 0.1], extras={'Y': 0.3, 'alpha_mlt': 1.5}, **kw)
    assert out['pars'] == LABELS + list(ARGS) + avrv + [1.0, 0.1]
    assert out['kw']['Y'] == 0.3 and out['kw']['alpha_mlt'] == 1.5
    out = predict(LABELS, *ARGS, [1.0, 0.1], extras={'alpha_mlt': 1.5}, **kw)
    assert 'Y' not in out['kw'] and out['kw']['alpha_mlt'] == 1.5


def test_legacy_nn_gets_no_keywords():
    out = predict(LABELS, *ARGS, [1.0, 0.1], avrv=False, extras={'Y': 0.3})
    assert out['pars'] == LABELS + list(ARGS) + [1.0, 0.1] and 'Y' not in out['kw']


def test_spec_extras_reads_the_nn():
    assert fitutils.spec_extras(FakeGM([])) == []
    assert fitutils.spec_extras(FakeGM(['Y', 'alpha_mlt'])) == ['Y', 'alpha_mlt']


def test_old_thepayne_with_new_nn_is_an_error():
    gm = FakeGM([], labels=('logt', 'logg', 'feh', 'afe', 'vmic', 'y', 'mlt'))
    del gm.specextrapars                    # ThePayne from before v3.0
    with pytest.raises(ValueError, match='update ThePayne'):
        fitutils.spec_extras(gm)
    old = FakeGM([])
    del old.specextrapars
    assert fitutils.spec_extras(old) == []


def trace(fn):
    return handlers.trace(handlers.seed(fn, random.PRNGKey(0))).get_trace()


def test_without_a_prior_nothing_is_sampled():
    assert trace(lambda: sample_specextras({}, ['Y', 'alpha_mlt'])) == {}
    assert handlers.seed(lambda: sample_specextras({}, ['Y', 'alpha_mlt']), random.PRNGKey(0))() == {}


def test_a_prior_makes_it_a_parameter():
    def fn():
        return sample_specextras({'Y': ['uniform', [0.2, 0.4]], 'alpha_mlt': ['fixed', 1.8]}, ['Y', 'alpha_mlt'])
    tr = trace(fn)
    assert tr['Y']['type'] == 'sample' and 0.2 < float(tr['Y']['value']) < 0.4
    assert tr['alpha_mlt']['type'] == 'deterministic' and float(tr['alpha_mlt']['value']) == 1.8
    assert set(handlers.seed(fn, random.PRNGKey(0))()) == {'Y', 'alpha_mlt'}


def test_prior_on_a_label_the_nn_does_not_take(capsys):
    assert trace(lambda: sample_specextras({'Y': ['uniform', [0.2, 0.4]]}, [])) == {}
    fitutils.check_specextras({'Y': ['uniform', [0.2, 0.4]]}, [])
    assert 'prior on Y is not used' in capsys.readouterr().out
    fitutils.check_specextras({'Y': ['uniform', [0.2, 0.4]]}, [[], ['Y', 'alpha_mlt']])
    fitutils.check_specextras({}, [])
    assert capsys.readouterr().out == ''


def test_range_check_warns(capsys):
    import json
    meta = {'input_ranges': json.dumps({'y': [0.08, 0.40], 'mlt': [1.0, 3.0], 'vmic': [0.5, 9.98]})}
    priors = fitutils.specsetup_shared({'Y': ['uniform', [0.0, 0.5]]}, specmetas=[meta], verbose=False)
    out = capsys.readouterr().out
    assert 'prior on Y extends outside' in out and 'alpha_mlt' not in out
    # the default vmic prior is inside the NN range and is left alone
    assert 'vmic' not in priors
    meta = {'input_ranges': json.dumps({'vmic': [1.0, 2.0]})}
    priors = fitutils.specsetup_shared({}, specmetas=[meta], isochrone=True, verbose=False)
    assert priors['vmic'] == ['uniform', [1.0, 2.0]]


def test_header_tags():
    assert fitutils.spectags_header('v3.0', 'v1') == {'SCWCVER': 'v3.0', 'SNNVER': 'v1'}
    assert fitutils.spectags_header(None, None) == {}
    assert fitutils.spectags_header(['v2.0', 'v3.0'], ['v1', None]) == {
        'SCWCVER0': 'v2.0', 'SCWCVER1': 'v3.0', 'SNNVER0': 'v1'}


V3 = os.environ.get('UBERMS_V3_SPECNN', '')


@pytest.mark.skipif(not os.path.isfile(V3), reason='set UBERMS_V3_SPECNN to a CWC v3.0 FlxEm file')
def test_v3_file_matches_thepayne():
    from Payne.jax.genmod import GenMod
    GM = GenMod()
    GM._initspecnn(nnpath=V3, nntype='FlxEm')
    assert fitutils.spec_extras(GM) == ['Y', 'alpha_mlt']
    import h5py
    with h5py.File(V3, 'r') as f:
        wave = np.asarray(f['wavelengths_A'], dtype=float)[100:-100:5]
    R = 0.9 * GM.PP.anns.anns.flux_meta['R_fwhm']
    pars = LABELS + [10.0, 5.0, 1.5, R, 0.0, 3.1, 1.0, 0.1]
    args = (GM.genspec, wave, LABELS, 10.0, 5.0, 1.5, R, [1.0, 0.1])
    direct = np.asarray(GM.genspec(pars, outwave=wave, modpoly=True, normalize=True, Y=0.35, alpha_mlt=1.5)[1])
    ours = np.asarray(fitutils.predict_spec(*args, avrv=True, extras={'Y': 0.35, 'alpha_mlt': 1.5}))
    np.testing.assert_array_equal(ours, direct)
    # without extras: ThePayne's defaults
    default = np.asarray(fitutils.predict_spec(*args, avrv=True))
    np.testing.assert_array_equal(
        default, np.asarray(GM.genspec(pars, outwave=wave, modpoly=True, normalize=True)[1]))
    assert not np.allclose(ours, default, rtol=1e-6, atol=0)
