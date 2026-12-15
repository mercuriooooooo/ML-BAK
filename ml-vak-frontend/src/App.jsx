import { useState } from 'react';
import Sidebar from './components/Sidebar';
import AIChat from './components/AIChat';
import DataAnalysis from './components/DataAnalysis';
import ModelMetrics from './components/ModelMetrics';
import OptunaTuning from './components/OptunaTuning';
import PlotsTab from './components/PlotsTab';
import api from './servises/api';

function TaskToggle({ example, onChange }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={example}
      aria-label={example ? 'Неагрегированные данные' : 'Агрегированные данные'}
      onClick={() => onChange(!example)}
      className="relative h-10 w-[4.5rem] shrink-0 rounded-full border-[3px] border-neutral-900 bg-white"
    >
      <span
        className={`absolute top-1/2 h-7 w-7 -translate-y-1/2 rounded-full border-[3px] border-[#3cb54a] bg-white transition-all duration-200 ${
          example ? 'left-[1.85rem]' : 'left-1'
        }`}
      />
    </button>
  );
}

const TASK_LABELS = {
  custom: 'Агрегированные данные',
  example: 'Неагрегированные данные',
};

export default function App() {
  const [activeTab, setActiveTab] = useState('data');
  const [task, setTask] = useState('custom');
  const [mlByTask, setMlByTask] = useState({ custom: null, example: null });
  const [tuneByTask, setTuneByTask] = useState({ custom: null, example: null });
  const [outlierCard, setOutlierCard] = useState(null);

  const mlResults = mlByTask[task];
  const tuneResults = tuneByTask[task];

  const handlePreview = (data) => {
    const features = data.features || [];
    setOutlierCard({
      id: `${task}-${Date.now()}`,
      role: 'ai',
      kind: 'outliers',
      task,
      taskLabel: TASK_LABELS[task],
      text: 'Данные прочитаны. Ниже ящики с усами по обучающей выборке. Галочкой отмечены признаки, где точки выходят за усы (правило 1.5·IQR). Снимите или добавьте отметки по графику — по отмеченным признакам уберу жёсткие выбросы и обучу модели.',
      image: data.boxplots_image,
      features,
      selected: features.filter((feature) => feature.iqr_outliers > 0).map((feature) => feature.name),
    });
  };

  const handleApplyOutliers = async (cardTask, features) => {
    const response = await api.post('/train', { features, task: cardTask });
    if (response.data.status !== 'success') {
      throw new Error(response.data.message || 'Не удалось обучить модели');
    }
    setMlByTask((prev) => ({ ...prev, [cardTask]: response.data.data }));
    setTuneByTask((prev) => ({ ...prev, [cardTask]: null }));
    return response.data.data;
  };

  const setTuneResults = (value) => {
    setTuneByTask((prev) => ({
      ...prev,
      [task]: typeof value === 'function' ? value(prev[task]) : value,
    }));
  };

  return (
    <div className="flex h-screen overflow-x-auto overflow-y-hidden bg-gray-100">
      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} />

      <main className="flex-1 flex flex-col overflow-y-auto p-6 min-w-[520px]">
        <header className="mb-6 flex items-start justify-between gap-6">
          <div>
            <h1 className="text-2xl font-bold text-gray-800">Разработка ML-ВАК</h1>
            <p className="text-gray-500">Система анализа данных и выбора оптимальной модели</p>
            {task === 'example' && (
              <p className="mt-2 text-sm text-amber-700">
                Пример работы с неагрегированными данными. Данные подгружены заранее.
              </p>
            )}
          </div>
          <div className="flex items-center gap-3 pt-1">
            <span className={`text-sm whitespace-nowrap ${task === 'custom' ? 'font-semibold text-gray-900' : 'text-gray-500'}`}>
              Агрегированные данные
            </span>
            <TaskToggle example={task === 'example'} onChange={(on) => setTask(on ? 'example' : 'custom')} />
            <span className={`text-sm whitespace-nowrap ${task === 'example' ? 'font-semibold text-gray-900' : 'text-gray-500'}`}>
              Неагрегированные данные
            </span>
          </div>
        </header>

        <div className="flex-1 bg-white rounded-xl shadow-sm border border-gray-200 p-6">
          {activeTab === 'data' && (
            <DataAnalysis key={task} task={task} mlResults={mlResults} onPreview={handlePreview} />
          )}
          {activeTab === 'models' && <ModelMetrics mlResults={mlResults} />}
          {activeTab === 'optuna' && (
            <OptunaTuning
              key={task}
              task={task}
              mlResults={mlResults}
              tuneResults={tuneResults}
              setTuneResults={setTuneResults}
            />
          )}
          {activeTab === 'plots' && <PlotsTab mlResults={mlResults} tuneResults={tuneResults} />}
        </div>
      </main>

      <AIChat
        mlResults={mlResults}
        tuneResults={tuneResults}
        outlierCard={outlierCard}
        onApplyOutliers={handleApplyOutliers}
      />
    </div>
  );
}
