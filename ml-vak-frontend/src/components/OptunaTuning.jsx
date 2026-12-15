import { useState } from 'react';
import { Settings, Zap } from 'lucide-react';
import api from '../servises/api';

export default function OptunaTuning({ task = 'custom', mlResults, tuneResults, setTuneResults }) {
  const [trials, setTrials] = useState(15);
  const [isTuning, setIsTuning] = useState(false);
  const [error, setError] = useState(null);

  if (!mlResults) {
    return <div className="flex items-center justify-center h-full text-gray-500">Сначала загрузите датасет на вкладке Анализ.</div>;
  }

  const handleOptimize = async () => {
    setIsTuning(true);
    setError(null);
    setTuneResults(null);

    try {
      const response = await api.post('/optimize', { n_trials: parseInt(trials), task });
      if (response.data.status === 'success') {
        setTuneResults(response.data.data);
      } else {
        setError(response.data.message);
      }
    } catch (err) {
      setError("Ошибка соединения с сервером Optuna");
    } finally {
      setIsTuning(false);
    }
  };

  return (
    <div className="flex flex-col space-y-6 pr-2">
      <h2 className="text-xl font-semibold text-gray-800 border-b pb-2 flex items-center gap-2">
        <Settings className="text-gray-600" /> Сводный тюнинг гиперпараметров
      </h2>

      <div className="bg-white p-6 rounded-xl border border-gray-200 shadow-sm flex gap-4 items-end">
        <div className="w-56">
          <label className="block text-sm font-medium text-gray-700 mb-1">Итерации (на каждую модель)</label>
          <input type="number" min="5" max="100" value={trials} onChange={(e) => setTrials(e.target.value)} className="w-full p-2 border rounded focus:ring-indigo-500" />
        </div>
        <button onClick={handleOptimize} disabled={isTuning} className="px-6 py-2 bg-indigo-600 text-white rounded hover:bg-indigo-700 disabled:bg-gray-400 flex items-center gap-2 shadow-sm">
          {isTuning ? 'Обучение всех моделей...' : <><Zap size={18}/> Запустить Optuna</>}
        </button>
      </div>

      {error && <div className="p-4 bg-red-50 text-red-700 rounded-lg">{error}</div>}

      {tuneResults && (
        <div className="overflow-x-auto shadow-sm border border-gray-200 rounded-lg">
          <p className="px-4 py-2 text-sm text-gray-600 bg-white border-b border-gray-100">
            Модели в тюнинге: {tuneResults.map((model) => model.name).join(', ')}
          </p>
          <table className="min-w-full text-sm text-left text-gray-600">
            <thead className="text-xs text-gray-700 uppercase bg-gray-100">
              <tr>
                <th rowSpan={2} className="px-4 py-3 align-bottom">Модель</th>
                <th colSpan={3} className="px-4 py-2 text-center text-blue-700 border-l border-gray-200">Train</th>
                <th colSpan={3} className="px-4 py-2 text-center text-orange-600 border-l border-gray-200">Test</th>
                <th rowSpan={2} className="px-4 py-3 align-bottom w-1/3 border-l border-gray-200">Найденные параметры</th>
              </tr>
              <tr>
                <th className="px-4 py-2 text-blue-700 border-l border-gray-200">R²</th>
                <th className="px-4 py-2 text-blue-700">RMSE</th>
                <th className="px-4 py-2 text-blue-700">MAPE, %</th>
                <th className="px-4 py-2 text-orange-600 border-l border-gray-200">R²</th>
                <th className="px-4 py-2 text-orange-600">RMSE</th>
                <th className="px-4 py-2 text-orange-600">MAPE, %</th>
              </tr>
            </thead>
            <tbody>
              {tuneResults.map((tunedModel) => {
                const baseModel = mlResults.metrics.find(m => m.name === tunedModel.name) || {};
                const trainR2Better = baseModel.train_R2 != null && tunedModel.tuned_train_R2 > baseModel.train_R2;
                const trainRmseBetter = baseModel.train_RMSE != null && tunedModel.tuned_train_RMSE < baseModel.train_RMSE;
                const trainMapeBetter = baseModel.train_MAPE != null && tunedModel.tuned_train_MAPE < baseModel.train_MAPE;
                const testR2Better = baseModel.test_R2 != null && tunedModel.tuned_R2 > baseModel.test_R2;
                const testRmseBetter = baseModel.test_RMSE != null && tunedModel.tuned_RMSE < baseModel.test_RMSE;
                const testMapeBetter = baseModel.test_MAPE != null && tunedModel.tuned_MAPE < baseModel.test_MAPE;

                return (
                  <tr key={tunedModel.name} className="bg-white border-b hover:bg-gray-50">
                    <td className="px-4 py-3 font-medium text-gray-900">{tunedModel.name}</td>
                    <td className={`px-4 py-3 font-semibold border-l border-gray-100 ${trainR2Better ? 'text-green-600' : 'text-gray-800'}`}>
                      {tunedModel.tuned_train_R2}
                    </td>
                    <td className={`px-4 py-3 ${trainRmseBetter ? 'text-green-600 font-semibold' : ''}`}>
                      {tunedModel.tuned_train_RMSE}
                    </td>
                    <td className={`px-4 py-3 ${trainMapeBetter ? 'text-green-600 font-semibold' : ''}`}>
                      {tunedModel.tuned_train_MAPE ?? '—'}
                    </td>
                    <td className={`px-4 py-3 font-semibold border-l border-gray-100 ${testR2Better ? 'text-green-600' : 'text-gray-800'}`}>
                      {tunedModel.tuned_R2}
                    </td>
                    <td className={`px-4 py-3 ${testRmseBetter ? 'text-green-600 font-semibold' : ''}`}>
                      {tunedModel.tuned_RMSE}
                    </td>
                    <td className={`px-4 py-3 ${testMapeBetter ? 'text-green-600 font-semibold' : ''}`}>
                      {tunedModel.tuned_MAPE ?? '—'}
                    </td>
                    <td className="px-4 py-3 text-xs font-mono text-gray-500 wrap-break-words border-l border-gray-100">
                      {JSON.stringify(tunedModel.best_params).replace(/["{}]/g, '').replace(/,/g, ', ')}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}