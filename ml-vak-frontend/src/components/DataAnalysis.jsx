import { useState } from 'react';
import { UploadCloud, CheckCircle } from 'lucide-react';
import api from '../servises/api';

export default function DataAnalysis({ mlResults, setMlResults }) {
  const [trainFile, setTrainFile] = useState(null);
  const [testFile, setTestFile] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleUpload = async () => {
    if (!trainFile || !testFile) return;
    setIsLoading(true);
    setError(null);
    
    const formData = new FormData();
    formData.append('train_file', trainFile);
    formData.append('test_file', testFile);

    try {
      const response = await api.post('/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      if (response.data.status === 'success') {
        setMlResults(response.data.data);
      } else {
        setError(response.data.message);
      }
    } catch (err) {
      setError('Ошибка загрузки. Проверьте файлы.');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex flex-col space-y-6">
      <h2 className="text-xl font-semibold border-b pb-2">Загрузка данных (Train / Test)</h2>
      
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

      <button 
        onClick={handleUpload} 
        disabled={!trainFile || !testFile || isLoading} 
        className="py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-400"
      >
        {isLoading ? 'Анализ...' : 'Запустить пайплайн'}
      </button>

      {error && <div className="p-4 bg-red-50 text-red-700 rounded-lg">{error}</div>}
      
      {mlResults && (
        <div className="p-4 bg-green-50 text-green-700 rounded-lg flex items-center gap-2">
          <CheckCircle size={20} /> Пайплайн успешно завершен. Модели обучены.
        </div>
      )}
    </div>
  );
}