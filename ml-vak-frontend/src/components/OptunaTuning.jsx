import { useState } from 'react';
import { Settings, Zap } from 'lucide-react';
import api from '../servises/api';

export default function OptunaTuning({ mlResults, tuneResults, setTuneResults }) {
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
      const response = await api.post('/optimize', { n_trials: parseInt(trials) });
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
    <div className="h-full flex flex-col space-y-6 overflow-y-auto pr-2">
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
          <table className="min-w-full text-sm text-left text-gray-600">
            <thead className="text-xs text-gray-700 uppercase bg-gray-100">
              <tr>
                <th className="px-4 py-3">Модель</th>
                <th className="px-4 py-3 text-gray-500">Базовый R²</th>
                <th className="px-4 py-3 text-indigo-700 font-bold border-r border-gray-200">Optuna R²</th>
                <th className="px-4 py-3 text-gray-500">Базовый RMSE</th>
                <th className="px-4 py-3 text-indigo-700 font-bold border-r border-gray-200">Optuna RMSE</th>
                <th className="px-4 py-3 w-1/3">Найденные параметры</th>
              </tr>
            </thead>
            <tbody>
              {tuneResults.map((tunedModel) => {
                // Находим базовые метрики этой же модели из глобального состояния
                const baseModel = mlResults.metrics.find(m => m.name === tunedModel.name) || {};
                const baseR2 = baseModel.test_R2 || 'N/A';
                const baseRMSE = baseModel.test_RMSE || 'N/A';
                
                // Проверяем, улучшилась ли метрика
                const isR2Improved = baseR2 !== 'N/A' && tunedModel.tuned_R2 > baseR2;
                const isRMSEImproved = baseRMSE !== 'N/A' && tunedModel.tuned_RMSE < baseRMSE;

                return (
                  <tr key={tunedModel.name} className="bg-white border-b hover:bg-gray-50">
                    <td className="px-4 py-3 font-medium text-gray-900">{tunedModel.name}</td>
                    <td className="px-4 py-3">{baseR2}</td>
                    <td className={`px-4 py-3 font-bold border-r border-gray-100 ${isR2Improved ? 'text-green-600' : 'text-gray-700'}`}>
                        {tunedModel.tuned_R2}
                    </td>
                    <td className="px-4 py-3">{baseRMSE}</td>
                    <td className={`px-4 py-3 font-bold border-r border-gray-100 ${isRMSEImproved ? 'text-green-600' : 'text-gray-700'}`}>
                        {tunedModel.tuned_RMSE}
                    </td>
                    <td className="px-4 py-3 text-xs font-mono text-gray-500 wrap-break-words">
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