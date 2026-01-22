/// Constantes globais do aplicativo
class AppConstants {
  // Configurações do modelo TFLite
  static const String modelPath = 'assets/model/model.tflite';
  static const String labelsPath = 'assets/model/labels.txt';
  
  // Configurações de áudio
  static const int sampleRate = 16000;
  static const double audioDuration = 5.0; // segundos
  static const int numSamples = 80000; // 5 * 16000
  
  // Configurações do espectrograma
  static const int nMels = 128;
  static const int nFft = 2048;
  static const int hopLength = 512;
  static const int numTimeFrames = 157; // Calculado: (numSamples / hopLength) + 1
  
  // Configurações do modelo
  static const int inputHeight = 128;
  static const int inputWidth = 157;
  static const int inputChannels = 3;
  
  // Labels (ordem deve bater com labels.txt)
  static const List<String> classLabels = [
    'Bronchitis',
    'Normal', 
    'Pneumonia',
  ];
  
  // UI
  static const double recordButtonSize = 120.0;
}
