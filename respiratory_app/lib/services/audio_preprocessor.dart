import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:fftea/fftea.dart';
import '../utils/constants.dart';

// Transforma o arquivo de audio em espectrograma
// Faz a mesma coisa que o Librosa do Python, so que em Dart
class AudioPreprocessor {
  static AudioPreprocessor? _instance;
  
  // Guarda algumas coisas em cache pra nao recalcular toda hora
  late List<List<double>> _melFilterbank;
  late List<double> _hannWindowCache;
  late FFT _fft;
  
  bool _isInitialized = false;
  
  AudioPreprocessor._() {
    _initDSP();
  }

  static AudioPreprocessor get instance {
    _instance ??= AudioPreprocessor._();
    return _instance!;
  }

  void _initDSP() {
    if (_isInitialized) return;
    
    _fft = FFT(AppConstants.nFft);
    
    // Monta a janela de Hann (suaviza as bordas do audio)
    _hannWindowCache = List.generate(AppConstants.nFft, (i) {
      return 0.5 * (1 - math.cos(2 * math.pi * i / (AppConstants.nFft)));
    });

    // Cria os filtros Mel (128 deles)
    _melFilterbank = _createMelFilterbank(
      AppConstants.nMels,
      AppConstants.nFft,
      AppConstants.sampleRate,
    );
    
    _isInitialized = true;
    print('[AudioPreprocessor] Pronto!');
  }

  // Recebe o caminho do WAV e retorna a "imagem do som" (espectrograma)
  Future<List<List<double>>> processAudio(String audioPath) async {
    try {
      // 1. Le o arquivo e converte pra numeros
      final audioData = await _readWavFile(audioPath);
      
      // 2. Ajusta pra ter exatamente 5 segundos
      final normalizedAudio = _normalizeDuration(audioData, AppConstants.numSamples);
      
      // 3. Faz a FFT (transforma o som em frequencias)
      // Librosa stft(center=True) faz pad de n_fft//2 em ambos os lados
      final stftMagnitudes = _computeSTFT(normalizedAudio);
      
      // Checa se deu certo
      if (stftMagnitudes.isEmpty || stftMagnitudes.length != AppConstants.numTimeFrames) {
        print('[AudioPreprocessor] Frames: ${stftMagnitudes.length} (esperava ${AppConstants.numTimeFrames})');
      }

      // 4. Aplica os filtros Mel
      final melSpec = _applyMelFilterbank(stftMagnitudes);
      
      // 5. Converte pra decibeis (fica mais facil de visualizar)
      final logMelSpec = _powerToDb(melSpec);
      
      // Debug: mostra alguns valores pra comparar com o Python
      print('[AudioPreprocessor] Tamanho: ${logMelSpec.length} x ${logMelSpec.isNotEmpty ? logMelSpec[0].length : 0}');
      
      return logMelSpec;

    } catch (e) {
      print('[AudioPreprocessor] Erro fatal no processamento: $e');
      rethrow;
    }
  }

  // ---------------------------------------------------------------------------
  // LEITURA DO ARQUIVO WAV
  // ---------------------------------------------------------------------------

  Future<List<double>> _readWavFile(String path) async {
    final file = File(path);
    if (!await file.exists()) throw Exception('Arquivo não encontrado: $path');
    
    final bytes = await file.readAsBytes();
    
    // Header WAV padrão tem 44 bytes.
    // Validar RIFF header simples
    if (bytes.length < 44) throw Exception('Arquivo WAV corrompido ou muito curto');
    
    // Ler Sample Rate do header (bytes 24-27, little endian)
    final sampleRate = bytes[24] | (bytes[25] << 8) | (bytes[26] << 16) | (bytes[27] << 24);
    if (sampleRate != AppConstants.sampleRate) {
      // Deveria ser 16kHz mas as vezes vem diferente
      print('[AudioPreprocessor] Sample rate: $sampleRate Hz');
    }

    final dataOffset = 44; // Header WAV tem 44 bytes
    final samples = <double>[];
    
    // Converte os bytes pra numeros entre -1 e 1
    for (int i = dataOffset; i < bytes.length - 1; i += 2) {
      int sample = bytes[i] | (bytes[i + 1] << 8);
      if (sample >= 32768) sample -= 65536;
      samples.add(sample / 32768.0);
    }
    
    return samples;
  }

  // Ajusta o audio pra ter o tamanho certo (corta ou preenche com zeros)
  List<double> _normalizeDuration(List<double> audio, int targetLength) {
    if (audio.length == targetLength) return audio;
    
    if (audio.length > targetLength) {
      // Muito longo, corta
      return audio.sublist(0, targetLength);
    } else {
      // Muito curto, preenche com silencio
      final padding = List.filled(targetLength - audio.length, 0.0);
      return [...audio, ...padding];
    }
  }

  // ---------------------------------------------------------------------------
  // PROCESSAMENTO DO SOM (FFT, Mel, dB)
  // ---------------------------------------------------------------------------

  // Calcula a FFT do audio em pedacos (frames)
  List<List<double>> _computeSTFT(List<double> audio) {
    final nFft = AppConstants.nFft;
    final hopLength = AppConstants.hopLength;
    
    // Adiciona zeros nas pontas (mesmo que o Librosa faz)
    final padAmount = nFft ~/ 2;
    final paddedAudio = [
      ...List.filled(padAmount, 0.0),
      ...audio,
      ...List.filled(padAmount, 0.0)
    ];
    
    // Calcula quantos pedacos vao ter
    final numFrames = 1 + (paddedAudio.length - nFft) ~/ hopLength;
    
    List<List<double>> magnitudes = [];
    
    for (int i = 0; i < numFrames; i++) {
      int start = i * hopLength;
      
      // Pega um pedaco e multiplica pela janela
      List<double> frame = List.filled(nFft, 0.0);
      for (int j = 0; j < nFft; j++) {
        if (start + j < paddedAudio.length) {
          frame[j] = paddedAudio[start + j] * _hannWindowCache[j];
        }
      }
      
      // Roda a FFT
      final stftComplex = _fft.realFft(frame);
      
      // Pega so a magnitude (ignora a fase)
      List<double> magFrame = [];
      int numBins = nFft ~/ 2 + 1;
      
      for (int k = 0; k < numBins; k++) {
        double re = stftComplex[k].x;
        double im = stftComplex[k].y;
        double mag = math.sqrt(re * re + im * im);
        magFrame.add(mag);
      }
      magnitudes.add(magFrame);
    }
    
    return magnitudes;
  }

  // Aplica os 128 filtros Mel no resultado da FFT
  List<List<double>> _applyMelFilterbank(List<List<double>> stftMag) {
    final nMels = AppConstants.nMels;
    final numFrames = stftMag.length;
    final nMels = AppConstants.nMels; // 128
    final numFrames = stftMag.length; // 157
    
    // Matriz de saida
    List<List<double>> melSpec = List.generate(nMels, (_) => List.filled(numFrames, 0.0));
    
    // Multiplica cada frame pelos filtros
    for (int frameIdx = 0; frameIdx < numFrames; frameIdx++) {
      final magSpectrum = stftMag[frameIdx];
      
      for (int melIdx = 0; melIdx < nMels; melIdx++) {
        double energy = 0.0;
        final filterRow = _melFilterbank[melIdx];
        
        for (int k = 0; k < filterRow.length; k++) {
          if (filterRow[k] > 0) {
            energy += filterRow[k] * magSpectrum[k];
          }
        }
        melSpec[melIdx][frameIdx] = energy;
      }
    }
    
    // Faz de novo usando magnitude ao quadrado (Power)
    for (int frameIdx = 0; frameIdx < numFrames; frameIdx++) {
        final magSpectrum = stftMag[frameIdx];
        
        for (int melIdx = 0; melIdx < nMels; melIdx++) {
            double dotProd = 0.0;
            final filterRow = _melFilterbank[melIdx];
            for(int k=0; k < filterRow.length; k++) {
                if (filterRow[k] > 0) {
                    dotProd += filterRow[k] * (magSpectrum[k] * magSpectrum[k]);
                }
            }
            melSpec[melIdx][frameIdx] = dotProd;
        }
    }

    return melSpec;
  }

  // Converte pra decibeis (escala mais facil de visualizar)
  List<List<double>> _powerToDb(List<List<double>> melSpec) {
    double topDb = 80.0;
    double topDb = 80.0;
    double ref = 1.0;
    
    // Acha o valor maximo pra usar como referencia
    double maxVal = 0.0;
    for (var row in melSpec) {
      for (var val in row) {
        if (val > maxVal) maxVal = val;
      }
    }
    ref = maxVal > 0 ? maxVal : 1.0;
    
    // Converte cada valor pra dB
    List<List<double>> dbSpec = [];
    for (var row in melSpec) {
      List<double> dbRow = [];
      for (var val in row) {
        // power_to_db: 10 * log10(val / ref)
        // clip at topDb (range)
        
        double db;
        if (val <= 1e-10) {
          db = -topDb; // silence floor
        } else {
          db = 10.0 * math.log(val / ref) / math.ln10;
        }
        
        // Ensure within range [-80, 0] relative to peak
        if (db < -topDb) db = -topDb;
        
        dbRow.add(db);
      }
      dbSpec.add(dbRow);
    }
    return dbSpec;
  }

  // Cria os 128 filtros triangulares na escala Mel
  List<List<double>> _createMelFilterbank(int n_mels, int n_fft, int sr) {
    final fMin = 0.0;
    final fMax = sr / 2.0;
    final nMels = n_mels;
    
    int nFreqs = n_fft ~/ 2 + 1;
    
    // Funcoes de conversao Hz <-> Mel
    double hzToMel(double f) => 2595.0 * math.log(1.0 + f / 700.0) / math.ln10;
    double melToHz(double m) => 700.0 * (math.pow(10.0, m / 2595.0) - 1.0);
    
    double minMel = hzToMel(fMin);
    double maxMel = hzToMel(fMax);
    
    List<double> melPoints = [];
    double step = (maxMel - minMel) / (nMels + 1);
    
    for (int i = 0; i < nMels + 2; i++) {
        melPoints.add(melToHz(minMel + i * step));
    }
    
    // Acha onde cada filtro fica nos bins da FFT
    List<int> binPoints = melPoints.map((hz) => ((n_fft + 1) * hz / sr).floor()).toList();
    
    List<List<double>> filters = List.generate(nMels, (_) => List.filled(nFreqs, 0.0));
    
    for (int i = 1; i <= nMels; i++) {
        int w_minus = binPoints[i-1];
        int w_center = binPoints[i];
        int w_plus = binPoints[i+1];
        
        for (int k = w_minus; k < w_center; k++) {
            filters[i-1][k] = (k - w_minus) / (w_center - w_minus);
        }
        for (int k = w_center; k < w_plus; k++) {
            filters[i-1][k] = (w_plus - k) / (w_plus - w_center);
        }
    }
    
    // Normaliza os filtros (igual ao Librosa)
    for (int i = 0; i < nMels; i++) {
        double enorm = 2.0 / (melPoints[i+2] - melPoints[i]);
        for(int k=0; k < nFreqs; k++) {
            filters[i][k] *= enorm;
        }
    }
    
    return filters;
  }
}
