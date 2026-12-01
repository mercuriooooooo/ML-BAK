import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

export default function ModelMetrics({ mlResults }) {
  if (!mlResults) {
    return (
      <div className="flex items-center justify-center h-full text-gray-500">
        Сначала загрузите датасет на вкладке «Анализ данных»
      </div>
    );
  }

  const metricsData = mlResults.metrics;

  return (
    <div className="h-full flex flex-col overflow-y-auto pr-2">
      <h2 className="text-xl font-semibold mb-4 text-gray-800">Сравнение точности ML-ВАК (Контроль переобучения)</h2>
      
      {/* График для Train (Сверху) */}
      <div className="mb-6">
        <h3 className="text-md font-medium text-gray-600 mb-2 border-l-4 border-blue-500 pl-2">Обучающая выборка (Train)</h3>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={metricsData} margin={{ top: 10, right: 10, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" tick={{fontSize: 12}} />
              <YAxis yAxisId="left" orientation="left" stroke="#3b82f6" domain={[0, 1]} />
              <YAxis yAxisId="right" orientation="right" stroke="#10b981" />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: '12px' }}/>
              <Bar yAxisId="left" dataKey="train_R2" fill="#3b82f6" name="R² Train (Выше - лучше)" />
              <Bar yAxisId="right" dataKey="train_RMSE" fill="#10b981" name="RMSE Train (Ниже - лучше)" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* График для Test (Снизу) */}
      <div className="mb-8">
        <h3 className="text-md font-medium text-gray-600 mb-2 border-l-4 border-orange-500 pl-2">Тестовая выборка (Test)</h3>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={metricsData} margin={{ top: 10, right: 10, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" tick={{fontSize: 12}} />
              <YAxis yAxisId="left" orientation="left" stroke="#f97316" domain={[0, 1]} />
              <YAxis yAxisId="right" orientation="right" stroke="#8b5cf6" />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: '12px' }}/>
              <Bar yAxisId="left" dataKey="test_R2" fill="#f97316" name="R² Test (Выше - лучше)" />
              <Bar yAxisId="right" dataKey="test_RMSE" fill="#8b5cf6" name="RMSE Test (Ниже - лучше)" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      
      {/* Сводная таблица */}
      <div className="overflow-x-auto shadow-sm border border-gray-200 rounded-lg">
        <table className="min-w-full text-sm text-left text-gray-600">
          <thead className="text-xs text-gray-700 uppercase bg-gray-100">
            <tr>
              <th className="px-4 py-3">Модель</th>
              <th className="px-4 py-3 text-blue-700">Train R²</th>
              <th className="px-4 py-3 text-blue-700">Train RMSE</th>
              <th className="px-4 py-3 text-orange-600 border-l">Test R²</th>
              <th className="px-4 py-3 text-orange-600">Test RMSE</th>
              <th className="px-4 py-3">Анализ</th>
            </tr>
          </thead>
          <tbody>
            {metricsData.map((row) => {
              const isOverfitting = (row.train_R2 - row.test_R2) > 0.15;
              return (
                <tr key={row.name} className="bg-white border-b hover:bg-gray-50">
                  <td className="px-4 py-3 font-medium text-gray-900">{row.name}</td>
                  <td className="px-4 py-3 font-semibold">{row.train_R2}</td>
                  <td className="px-4 py-3">{row.train_RMSE}</td>
                  <td className="px-4 py-3 font-semibold border-l">{row.test_R2}</td>
                  <td className="px-4 py-3">{row.test_RMSE}</td>
                  <td className="px-4 py-3">
                    {isOverfitting ? (
                      <span className="bg-red-100 text-red-800 px-2 py-1 rounded text-xs">Переобучение</span>
                    ) : (row.test_R2 > 0.8) ? (
                      <span className="bg-green-100 text-green-800 px-2 py-1 rounded text-xs">Стабильно</span>
                    ) : (
                      <span className="bg-gray-100 text-gray-800 px-2 py-1 rounded text-xs">Норма</span>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}