import { useState } from 'react';
import { ChevronDown, ChevronUp, AlertTriangle, LineChart as LineChartIcon, Zap } from 'lucide-react';
import ZoomableImage from './ZoomableImage';
import { PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer } from 'recharts';

export default function PlotsTab({ mlResults, tuneResults }) {
  // Управление состоянием трех шторок (по умолчанию открыта первая)
  const [openSections, setOpenSections] = useState({
    anomalies: true,
    beforeTuning: true,
    afterTuning: false,
  });

  const toggleSection = (key) => {
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  if (!mlResults) {
    return (
      <div className="flex items-center justify-center h-full text-gray-500">
        Сначала загрузите Train и Test датасеты на вкладке «Анализ данных».
      </div>
    );
  }

  const anomalyChartData = [
    { name: 'Чистые данные (Train)', value: mlResults.final_rows || 0, color: '#10b981' },
    { name: 'Жесткие выбросы (IQR+Z)', value: mlResults.hard_outliers || 0, color: '#f97316' },
    { name: 'Аномалии (IF+LOF+DBSCAN)', value: mlResults.ensemble_anomalies || 0, color: '#ef4444' },
  ];

  return (
    <div className="h-full flex flex-col space-y-4 overflow-y-auto pr-2">
      <h2 className="text-xl font-semibold text-gray-800 border-b pb-2 flex items-center gap-2">
        <LineChartIcon className="text-blue-500" /> Графический анализ
      </h2>

      {mlResults.forecast_image && (
        <div className="border border-gray-200 rounded-xl p-4 bg-white shadow-sm">
          <h3 className="font-semibold text-gray-800 mb-3 pb-2 border-b">
            Прогноз ФС Ткк по времени и топ неколлинеарных признаков
          </h3>
          <ZoomableImage
            src={`data:image/png;base64,${mlResults.forecast_image}`}
            alt="Прогноз ФС Ткк и корреляции признаков"
            className="w-full h-auto rounded-lg object-contain"
          />
        </div>
      )}

      {/* ШТОРКА 1: Аномалии и выбросы */}
      <div className="border border-gray-200 rounded-xl bg-white shadow-sm overflow-hidden">
        <button
          onClick={() => toggleSection('anomalies')}
          className="w-full px-6 py-4 flex items-center justify-between bg-gray-50 hover:bg-gray-100 transition-colors"
        >
          <span className="font-semibold text-gray-800 flex items-center gap-2">
            <AlertTriangle size={20} className="text-orange-500" />
            1. Графики с аномалиями и выбросами
          </span>
          {openSections.anomalies ? <ChevronUp size={20} /> : <ChevronDown size={20} />}
        </button>

        {openSections.anomalies && (
          <div className="p-6 space-y-6 border-t border-gray-200">
            {/* Верхний блок: статистика и кольцевая диаграмма */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-center">
              <div className="space-y-3 text-sm text-gray-700">
                <div className="flex justify-between p-3 bg-gray-50 rounded-lg">
                  <span>Исходных строк (Train):</span>
                  <span className="font-bold">{mlResults.initial_rows ?? '—'}</span>
                </div>
                <div className="flex justify-between p-3 bg-orange-50 text-orange-700 rounded-lg">
                  <span>Удалено жестких выбросов (IQR + Z-score):</span>
                  <span className="font-bold">{mlResults.hard_outliers ?? 0}</span>
                </div>
                <div className="p-3 bg-orange-50/60 text-orange-800 rounded-lg text-xs">
                  Признаки, отмеченные в чате: {(mlResults.outlier_features || []).join(', ') || 'не отмечены'}
                </div>
                <div className="flex justify-between p-3 bg-red-50 text-red-700 rounded-lg">
                  <span>Удалено ансамблевых аномалий (IF + LOF + DBSCAN):</span>
                  <span className="font-bold">{mlResults.ensemble_anomalies ?? 0}</span>
                </div>
                <div className="flex justify-between p-3 bg-green-50 text-green-700 rounded-lg">
                  <span>Чистых строк для обучения:</span>
                  <span className="font-bold">{mlResults.final_rows}</span>
                </div>
                <div className="flex justify-between p-3 bg-blue-50 text-blue-700 rounded-lg">
                  <span>Строк в тестовой выборке (Test):</span>
                  <span className="font-bold">{mlResults.test_rows}</span>
                </div>
              </div>

              <div className="w-full h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={anomalyChartData}
                      cx="50%"
                      cy="45%"
                      innerRadius={60}
                      outerRadius={90}
                      paddingAngle={3}
                      dataKey="value"
                    >
                      {anomalyChartData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip formatter={(value) => [`${value} строк`, 'Количество']} />
                    <Legend verticalAlign="bottom" height={36} iconType="circle" />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Сетка Boxplots по признакам */}
            {mlResults.boxplots_image && (
              <div className="border border-gray-200 rounded-xl p-4 bg-white">
                <h3 className="font-semibold text-gray-800 mb-3 pb-2 border-b">
                  Распределение признаков и статистические выбросы (Boxplots)
                </h3>
                <ZoomableImage
                  src={`data:image/png;base64,${mlResults.boxplots_image}`}
                  alt="Boxplots признаков"
                  className="w-full h-auto rounded-lg object-contain"
                />
              </div>
            )}

            {/* 2D-карта ансамблевых аномалий */}
            {mlResults.anomalies_scatter_image && (
              <div className="border border-gray-200 rounded-xl p-4 bg-white">
                <h3 className="font-semibold text-gray-800 mb-3 pb-2 border-b">
                  Карта ансамблевых аномалий (IF + LOF + DBSCAN)
                </h3>
                <div className="mx-auto max-w-2xl">
                  <ZoomableImage
                    src={`data:image/png;base64,${mlResults.anomalies_scatter_image}`}
                    alt="Карта аномалий"
                    className="w-full h-auto rounded-lg object-contain"
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* ШТОРКА 2: Графики до подбора гиперпараметров */}
      <div className="border border-gray-200 rounded-xl bg-white shadow-sm overflow-hidden">
        <button
          onClick={() => toggleSection('beforeTuning')}
          className="w-full px-6 py-4 flex items-center justify-between bg-gray-50 hover:bg-gray-100 transition-colors"
        >
          <span className="font-semibold text-gray-800 flex items-center gap-2">
            <LineChartIcon size={20} className="text-blue-600" />
            2. Графики моделей до подбора гиперпараметров
          </span>
          {openSections.beforeTuning ? <ChevronUp size={20} /> : <ChevronDown size={20} />}
        </button>

        {openSections.beforeTuning && (
          <div className="p-6 grid grid-cols-1 xl:grid-cols-2 gap-6 border-t border-gray-200">
            {mlResults.metrics.map((model) => (
              <div key={model.name} className="border border-gray-200 rounded-xl p-4 bg-white shadow-sm flex flex-col">
                <div className="flex justify-between items-center mb-3 pb-2 border-b">
                  <h3 className="font-semibold text-gray-800">{model.name}</h3>
                  <span className="text-xs bg-blue-50 text-blue-700 px-2 py-1 rounded font-medium">
                    Test R²: {model.test_R2} | RMSE: {model.test_RMSE}
                  </span>
                </div>
                {model.plot_image ? (
                  <ZoomableImage
                    src={`data:image/png;base64,${model.plot_image}`}
                    alt={`График ${model.name}`}
                    className="w-full h-auto rounded-lg object-contain"
                  />
                ) : (
                  <p className="text-sm text-gray-400 text-center py-8">Изображение графика не найдено</p>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* ШТОРКА 3: Графики после подбора гиперпараметров */}
      <div className="border border-gray-200 rounded-xl bg-white shadow-sm overflow-hidden">
        <button
          onClick={() => toggleSection('afterTuning')}
          className="w-full px-6 py-4 flex items-center justify-between bg-gray-50 hover:bg-gray-100 transition-colors"
        >
          <span className="font-semibold text-gray-800 flex items-center gap-2">
            <Zap size={20} className="text-indigo-600" />
            3. Графики моделей после подбора гиперпараметров (Optuna)
          </span>
          {openSections.afterTuning ? <ChevronUp size={20} /> : <ChevronDown size={20} />}
        </button>

        {openSections.afterTuning && (
          <div className="p-6 border-t border-gray-200">
            {!tuneResults ? (
              <div className="text-center py-8 text-gray-500">
                Тюнинг еще не запускался. Перейдите на вкладку «Тюнинг (Optuna)» и нажмите «Запустить Optuna».
              </div>
            ) : (
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
                {tuneResults.map((model) => (
                  <div key={model.name} className="border border-indigo-100 rounded-xl p-4 bg-white shadow-sm flex flex-col">
                    <div className="flex justify-between items-center mb-3 pb-2 border-b">
                      <h3 className="font-semibold text-gray-800">{model.name}</h3>
                      <span className="text-xs bg-green-50 text-green-700 px-2 py-1 rounded font-medium">
                        Optuna R²: {model.tuned_R2} | RMSE: {model.tuned_RMSE}
                      </span>
                    </div>
                    {model.plot_image ? (
                      <ZoomableImage
                        src={`data:image/png;base64,${model.plot_image}`}
                        alt={`График ${model.name} после Optuna`}
                        className="w-full h-auto rounded-lg object-contain"
                      />
                    ) : (
                      <p className="text-sm text-gray-400 text-center py-8">Изображение графика не найдено</p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}