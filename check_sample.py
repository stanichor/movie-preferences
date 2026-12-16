"""Reproduce the complete sample and the first EM update from initialization."""
import json
import numpy as np
from inputs import verify
from paths import RESULTS
from preference_prior.fit import load_data, fit

if __name__ == '__main__':
    verify()
    data = load_data()
    ref = json.loads((RESULTS/'population-prior.json').read_text())
    assert (len(data.user_ids),len(data.ratings)) == (ref['users'],ref['ratings'])
    *_, history = fit(data, np.arange(len(data.user_ids)), max_iterations=1)
    for key in ('log_likelihood','residual_variance','relative_parameter_change'):
        np.testing.assert_allclose(history[0][key],ref['history'][0][key],rtol=1e-8)
    print('Full sample and first EM step match.')
