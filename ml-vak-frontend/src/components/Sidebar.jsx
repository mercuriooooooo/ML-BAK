import { Database, BarChart2, Settings, LineChart } from 'lucide-react';

export default function Sidebar({ activeTab, setActiveTab }) {
  // Определяем все вкладки в одном массиве для удобства
  const menuItems = [
    { id: 'data', label: 'Анализ данных', icon: <Database size={20} /> },
    { id: 'models', label: 'Сравнение моделей', icon: <BarChart2 size={20} /> },
    { id: 'optuna', label: 'Тюнинг (Optuna)', icon: <Settings size={20} /> },
    // НОВАЯ КНОПКА ЗДЕСЬ:
    { id: 'plots', label: 'Графики (Scatter)', icon: <LineChart size={20} /> } 
  ];

  return (
    <div className="w-64 shrink-0 bg-white border-r border-gray-200 flex flex-col z-10 shadow-sm">
      <div className="p-6 border-b border-gray-100">
        <h2 className="text-xl font-bold text-gray-800 tracking-tight">ML-VAK</h2>
        <p className="text-xs text-gray-500 mt-1">Панель управления</p>
      </div>
      
      <nav className="flex-1 p-4 space-y-2 overflow-y-auto">
        {menuItems.map((item) => (
          <button
            key={item.id}
            onClick={() => setActiveTab(item.id)}
            className={`w-full flex items-center gap-3 px-4 py-3 rounded-lg transition-colors text-sm font-medium ${
              activeTab === item.id
                ? 'bg-blue-600 text-white shadow-md' // Активная вкладка
                : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900' // Неактивная вкладка
            }`}
          >
            {item.icon}
            {item.label}
          </button>
        ))}
      </nav>
    </div>
  );
}