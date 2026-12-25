"""Local Flask interface for the Stage 3 Exp07 predictor."""
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '3 Prediction and Screening'))
from predict import load_model, predict as predict_energy

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model, epoch = load_model(device)


@app.get('/')
def index():
    return render_template('index.html', epoch=epoch)


@app.get('/health')
def health():
    return jsonify(status='ok', model_loaded=True, model='Exp07', epoch=epoch, device=device)


@app.errorhandler(413)
def too_large(error):
    return jsonify(success=False, error='Total upload exceeds 16 MiB.'), 413


@app.post('/predict')
def predict():
    crystal = request.files.get('crystal_cif')
    molecule = request.files.get('molecule_cif')
    if not all(f and f.filename.lower().endswith('.cif') for f in (crystal, molecule)):
        return jsonify(success=False, error='Select both crystal and molecule CIF files.'), 400
    try:
        hkl = [int(request.form[f'miller_{axis}']) for axis in 'hkl']
        if not any(hkl):
            raise ValueError
    except (ValueError, KeyError):
        return jsonify(success=False, error='Enter three integer Miller indices, not all zero.'), 400

    with TemporaryDirectory() as folder:
        a, b = Path(folder)/'crystal.cif', Path(folder)/'molecule.cif'
        crystal.save(a)
        molecule.save(b)
        try:
            energy = predict_energy(model, a, b, hkl, device)
            if not math.isfinite(energy):
                raise ValueError('Non-finite model output')
        except (ValueError, KeyError, IndexError, TypeError, OverflowError, ZeroDivisionError):
            app.logger.exception('Invalid structure or indices')
            return jsonify(success=False, error='Check CIF structures, elements and Miller indices.'), 400
        except Exception:
            app.logger.exception('Prediction failed')
            return jsonify(success=False, error='Prediction failed. Check the local server log.'), 500
    return jsonify(success=True, adsorption_energy=energy, miller_indices=hkl,
                   crystal_file=crystal.filename, molecule_file=molecule.filename,
                   model='Exp07', epoch=epoch, unit='eV', value_type='model_prediction')


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
