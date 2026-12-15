import { useEffect, useRef, useState } from 'react';
import { UploadCloud, CheckCircle, FileCheck } from 'lucide-react';
import api from '../servises/api';

function PreparationCard({ preparation }) {
  if (!preparation) return null;
  return (
    <div className="border border-gray-200 rounded-xl p-5 bg-slate-50 space-y-4">
      <h3 className="font-semibold text-gray-800">Как собрана выборка</h3>
      <ol className="list-decimal pl-5 space-y-2 text-sm text-gray-700">
        {preparation.steps.map((step) => (
          <li key={step}>{step}</li>
        ))}
      </ol>
      <div className="overflow-x-auto border border-gray-200 rounded-lg bg-white">
        <table className="min-w-full text-sm text-left text-gray-700">
          <thead className="text-xs uppercase bg-gray-100 text-gray-600">
            <tr>
              <th className="px-4 py-2">Отобранный признак</th>
              <th className="px-4 py-2">Корреляция с ФС Ткк</th>
            </tr>
          </thead>
          <tbody>
            {preparation.selected_features.map((feature) => (
              <tr key={feature.name} className="border-t border-gray-100">
                <td className="px-4 py-2 font-medium text-gray-900">{feature.name}</td>
                <td className="px-4 py-2">{feature.corr}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function DataAnalysis({ task, mlResults, onPreview }) {
  const isExample = task === 'example';
  const [trainFile, setTrainFile] = useState(null);
  const [testFile, setTestFile] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [phase, setPhase] = useState('idle');
  const [preparation, setPreparation] = useState(mlResults?.preparation || null);
  const seenResults = useRef(mlResults);

  useEffect(() => {
    if (mlResults?.preparation) setPreparation(mlResults.preparation);
    if (mlResults && mlResults !== seenResults.current) {
      seenResults.current = mlResults;
      setPhase('done');
    }
  }, [mlResults]);

  const handleStart = async () => {
    if (!isExample && (!trainFile || !testFile)) return;
    setIsLoading(true);
    setError(null);
    setPhase('running');

    try {
      const response = isExample
        ? await api.post('/preview/example')
        : await api.post('/preview', (() => {
            const formData = new FormData();
            formData.append('train_file', trainFile);
            formData.append('test_file', testFile);
            return formData;
          })(), {
            headers: { 'Content-Type': 'multipart/form-data' },
          });

      if (response.data.status === 'success') {
        setPhase('awaiting');
        setPreparation(response.data.data.preparation || null);
        onPreview(response.data.data);
      } else {
        setPhase('idle');
        setError(response.data.message);
      }
    } catch (err) {
      setPhase('idle');
      setError('Ошибка загрузки. Проверьте, что бэкенд запущен и файлы читаются.');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex flex-col space-y-6">
      <h2 className="text-xl font-semibold border-b pb-2">
        {isExample ? 'Пример данных (уже загружен)' : 'Загрузка данных (Train / Test)'}
      </h2>

      {isExample ? (
        <div className="p-6 border border-amber-200 rounded-xl bg-amber-50 space-y-3">
          <p className="text-sm text-amber-900">
            Тот же пример с концом кипения бензиновой фракции. Файлы выбирать не нужно. Это интерактивный пример.
          </p>
          <div className="flex flex-col gap-2 text-sm text-gray-700">
            <span className="inline-flex items-center gap-2">
              <FileCheck size={16} className="text-green-600" /> Benz_LAB_FBP.xls
            </span>
            <span className="inline-flex items-center gap-2">
              <FileCheck size={16} className="text-green-600" /> Output_C200_10MIN_20261110.xlsx
            </span>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-4">
          <div className="p-6 border-2 border-dashed border-gray-300 rounded-xl bg-gray-50 flex flex-col items-center">
            <UploadCloud className="text-blue-500 mb-2" size={32} />
            <span className="font-medium text-gray-700 mb-2">Обучающая выборка (Train)</span>
            <input type="file" accept=".csv" onChange={(e) => setTrainFile(e.target.files[0])} />
          </div>
          <div className="p-6 border-2 border-dashed border-gray-300 rounded-xl bg-gray-50 flex flex-col items-center">
            <UploadCloud className="text-green-500 mb-2" size={32} />
            <span className="font-medium text-gray-700 mb-2">Тестовая выборка (Test)</span>
            <input type="file" accept=".csv" onChange={(e) => setTestFile(e.target.files[0])} />
          </div>
        </div>
      )}

      <button
        onClick={handleStart}
        disabled={(!isExample && (!trainFile || !testFile)) || isLoading}
        className="py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-400"
      >
        {isLoading
          ? (isExample ? 'Стыкую лабораторию с телеметрией...' : 'Читаю данные и строю ящики с усами...')
          : 'Запустить обработку'}
      </button>

      {isExample && <PreparationCard preparation={preparation} />}

      {error && <div className="p-4 bg-red-50 text-red-700 rounded-lg">{error}</div>}

      {phase === 'awaiting' && (
        <div className="p-4 bg-amber-50 text-amber-800 rounded-lg">
          График уже в чате справа. Отметьте признаки с выбросами и нажмите «Убрать выбросы и обучить».
        </div>
      )}

      {mlResults && phase !== 'running' && phase !== 'awaiting' && (
        <div className="p-4 bg-green-50 text-green-700 rounded-lg flex items-center gap-2">
          <CheckCircle size={20} /> Пайплайн успешно завершен. Модели обучены.
        </div>
      )}
    </div>
  );
}
