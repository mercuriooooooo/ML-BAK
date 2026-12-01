import { useState } from 'react';
import Sidebar from './components/Sidebar';
import AIChat from './components/AIChat';
import DataAnalysis from './components/DataAnalysis';
import ModelMetrics from './components/ModelMetrics';
import OptunaTuning from './components/OptunaTuning';
import PlotsTab from './components/PlotsTab';

export default function App() {
  const [activeTab, setActiveTab] = useState('data');
  const [mlResults, setMlResults] = useState(null); 
  const [tuneResults, setTuneResults] = useState(null); 

  return (
    <div className="flex h-screen overflow-hidden bg-gray-100">
      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} />

      <main className="flex-1 flex flex-col overflow-y-auto p-6">
        <header className="mb-6">
          <h1 className="text-2xl font-bold text-gray-800">Разработка ML-ВАК</h1>
          <p className="text-gray-500">Система анализа данных и выбора оптимальной модели</p>
        </header>

        <div className="flex-1 bg-white rounded-xl shadow-sm border border-gray-200 p-6">
          {activeTab === 'data' && <DataAnalysis mlResults={mlResults} setMlResults={setMlResults} />}
          {activeTab === 'models' && <ModelMetrics mlResults={mlResults} />}
          {activeTab === 'optuna' && (
            <OptunaTuning mlResults={mlResults} tuneResults={tuneResults} setTuneResults={setTuneResults} />
          )}
          {activeTab === 'plots' && <PlotsTab mlResults={mlResults} tuneResults={tuneResults} />}
        </div>
      </main>

      <AIChat mlResults={mlResults} tuneResults={tuneResults} />
    </div>
  );
}