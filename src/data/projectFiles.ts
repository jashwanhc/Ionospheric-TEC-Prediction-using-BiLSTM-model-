import configPy from '../../tec_bilstm/config.py?raw';
import dataDownloadPy from '../../tec_bilstm/data_download.py?raw';
import preprocessingPy from '../../tec_bilstm/preprocessing.py?raw';
import modelPy from '../../tec_bilstm/model.py?raw';
import trainPy from '../../tec_bilstm/train.py?raw';
import evaluatePy from '../../tec_bilstm/evaluate.py?raw';
import predictPy from '../../tec_bilstm/predict.py?raw';
import mainPy from '../../tec_bilstm/main.py?raw';
import testPipelinePy from '../../tec_bilstm/tests/test_pipeline.py?raw';
import requirementsTxt from '../../tec_bilstm/requirements.txt?raw';
import readmeMd from '../../tec_bilstm/README.md?raw';
import pytestIni from '../../tec_bilstm/pytest.ini?raw';

export interface ProjectFileEntry {
  path: string;
  folder: string;
  name: string;
  language: 'python' | 'text' | 'markdown' | 'ini';
  role: string;
  content: string;
  lines: number;
}

const RAW_FILES: Omit<ProjectFileEntry, 'lines'>[] = [
  {
    path: 'tec_bilstm/config.py',
    folder: 'root',
    name: 'config.py',
    language: 'python',
    role: 'Hyperparameters, site coordinates, horizons, condition thresholds, paths',
    content: configPy,
  },
  {
    path: 'tec_bilstm/data_download.py',
    folder: 'root',
    name: 'data_download.py',
    language: 'python',
    role: 'IONEX parser, bilinear interpolation, OMNI2 loader, synthetic fallback',
    content: dataDownloadPy,
  },
  {
    path: 'tec_bilstm/preprocessing.py',
    folder: 'root',
    name: 'preprocessing.py',
    language: 'python',
    role: 'Gap handling (<=3 h), cyclic time features, leak-free scaling, sequences',
    content: preprocessingPy,
  },
  {
    path: 'tec_bilstm/model.py',
    folder: 'root',
    name: 'model.py',
    language: 'python',
    role: 'PyTorch BiLSTM, UniLSTM baseline, Persistence & Climatology helpers',
    content: modelPy,
  },
  {
    path: 'tec_bilstm/train.py',
    folder: 'root',
    name: 'train.py',
    language: 'python',
    role: 'Training loop, ReduceLROnPlateau, EarlyStopping, deterministic seeding',
    content: trainPy,
  },
  {
    path: 'tec_bilstm/evaluate.py',
    folder: 'root',
    name: 'evaluate.py',
    language: 'python',
    role: 'RMSE/MAE/MAPE/Pearson metrics, condition splits, CSV/MD/PNG outputs',
    content: evaluatePy,
  },
  {
    path: 'tec_bilstm/predict.py',
    folder: 'root',
    name: 'predict.py',
    language: 'python',
    role: 'Real-time predict(input_window) function and inference CLI',
    content: predictPy,
  },
  {
    path: 'tec_bilstm/main.py',
    folder: 'root',
    name: 'main.py',
    language: 'python',
    role: 'End-to-end pipeline with --synthetic, --horizon, --site-lat, --site-lon',
    content: mainPy,
  },
  {
    path: 'tec_bilstm/tests/test_pipeline.py',
    folder: 'tests',
    name: 'test_pipeline.py',
    language: 'python',
    role: 'pytest unit tests for parser, leakage prevention, sequences, metrics',
    content: testPipelinePy,
  },
  {
    path: 'tec_bilstm/pytest.ini',
    folder: 'root',
    name: 'pytest.ini',
    language: 'ini',
    role: 'Pytest import path and test discovery configuration',
    content: pytestIni,
  },
  {
    path: 'tec_bilstm/requirements.txt',
    folder: 'root',
    name: 'requirements.txt',
    language: 'text',
    role: 'Pinned minimum runtime and testing dependencies',
    content: requirementsTxt,
  },
  {
    path: 'tec_bilstm/README.md',
    folder: 'root',
    name: 'README.md',
    language: 'markdown',
    role: 'Setup, run instructions, real data notes, expected results guidance',
    content: readmeMd,
  },
];

export const PROJECT_FILES: ProjectFileEntry[] = RAW_FILES.map((file) => ({
  ...file,
  lines: file.content.trimEnd().split('\n').length,
}));
