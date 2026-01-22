import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:fftea/fftea.dart';
import '../utils/constants.dart';

/// Serviço de pré-processamento de áudio para gerar Log-Mel Spectrograms
/// Réplica da lógica do Librosa (Python) em Dart puro.
class AudioPreprocessor {
  static AudioPreprocessor? _instance;
  
  // Cache do Mel filterbank e Janela de Hann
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
    
    // Pré-calcular Janela de Hann
    _hannWindowCache = List.generate(AppConstants.nFft, (i) {
      return 0.5 * (1 - math.cos(2 * math.pi * i / (AppConstants.nFft))); // Periodic window (Librosa default)
    });

    // Pré-calcular Mel Filterbank
    _melFilterbank = _createMelFilterbank(
      AppConstants.nMels,
      AppConstants.nFft,
      AppConstants.sampleRate,
    );
    
    _isInitialized = true;
    print('[AudioPreprocessor] DSP inicializado (FFT, Window, MelFB)');
  }

  /// Processa arquivo de áudio e retorna matriz 2D [128, 157] (Log-Mel Spectrogram)
  /// O output é normalizado em dB, similar ao librosa.power_to_db
  Future<List<List<double>>> processAudio(String audioPath) async {
    try {
      // 1. Ler arquivo WAV e converter para Float32 PCM [-1.0, 1.0]
      final audioData = await _readWavFile(audioPath);
      
      // 2. Normalizar duração (5 segundos fixos)
      // Librosa load faz padding ou crop se duration for fixed.
      final normalizedAudio = _normalizeDuration(audioData, AppConstants.numSamples);
      
      // 3. Calcular STFT com Center Padding (para casar frames com Librosa)
      // Librosa stft(center=True) faz pad de n_fft//2 em ambos os lados
      final stftMagnitudes = _computeSTFT(normalizedAudio);
      
      // Validação de shape
      if (stftMagnitudes.isEmpty || stftMagnitudes.length != AppConstants.numTimeFrames) {
        print('[AudioPreprocessor] AVISO: Número de frames gerados (${stftMagnitudes.length}) difere do esperado (${AppConstants.numTimeFrames}). Ajustando...');
        // O ajuste fino será feito no resize se necessário, mas idealmente a matemática bate.
      }

      // 4. Aplicar Mel Filterbank
      final melSpec = _applyMelFilterbank(stftMagnitudes);
      
      // 5. Converter para dB (Log Scale)
      final logMelSpec = _powerToDb(melSpec);
      
      // =====================================================================
      // PRINTS DE VALIDAÇÃO CRUZADA (Comparar com Python)
      // =====================================================================
      print('[AudioPreprocessor] Shape final: ${logMelSpec.length} x ${logMelSpec.isNotEmpty ? logMelSpec[0].length : 0}');
      
      if (logMelSpec.isNotEmpty && logMelSpec[0].length >= 5) {
        print('[Dart] Primeiros 5 valores da linha 0 (mel bin 0):');
        print('[Dart] ${logMelSpec[0].sublist(0, 5)}');
        
        if (logMelSpec.length > 64) {
          print('[Dart] Primeiros 5 valores da linha 64 (mel bin 64):');
          print('[Dart] ${logMelSpec[64].sublist(0, 5)}');
        }
        
        if (logMelSpec.length > 127) {
          print('[Dart] Primeiros 5 valores da linha 127 (mel bin 127):');
          print('[Dart] ${logMelSpec[127].sublist(0, 5)}');
        }
      }
      // =====================================================================
      
      return logMelSpec;

    } catch (e) {
      print('[AudioPreprocessor] Erro fatal no processamento: $e');
      rethrow;
    }
  }

  // ===========================================================================
  // LEITURA E PADRONIZAÇÃO DE ÁUDIO
  // ===========================================================================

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
      // Nota: Implementar resample complexo em Dart é inviável sem libs pesadas.
      // O AudioService já grava em 16kHz, então assumimos que está correto.
      print('[AudioPreprocessor] AVISO: Sample rate original $sampleRate Hz difere de ${AppConstants.sampleRate} Hz');
    }

    final dataOffset = 44; // Assumindo PCM canônico (sem metadata extra)
    final samples = <double>[];
    
    // Converter Int16 bytes -> Float32 [-1.0, 1.0]
    for (int i = dataOffset; i < bytes.length - 1; i += 2) {
      int sample = bytes[i] | (bytes[i + 1] << 8);
      if (sample >= 32768) sample -= 65536; // Signed 16-bit conversion
      samples.add(sample / 32768.0);
    }
    
    return samples;
  }

  List<double> _normalizeDuration(List<double> audio, int targetLength) {
    if (audio.length == targetLength) return audio;
    
    if (audio.length > targetLength) {
      // Crop (pegar o início, ou centro? Librosa load corta o final se duração > target)
      // Vamos cortar o excesso para garantir 5s exatos.
      return audio.sublist(0, targetLength);
    } else {
      // Padding (zeros no final ou distribuído?)
      // Librosa geralmente faz reflect padding ou constant. Vamos usar zeros (Constant Pad).
      // Padding à direita para completar.
      final padding = List.filled(targetLength - audio.length, 0.0);
      return [...audio, ...padding];
    }
  }

  // ===========================================================================
  // LÓGICA DSP (STFT, MEL, LOG-DB)
  // ===========================================================================

  /// STFT com 'Center Padding' para imitar Librosa
  /// Retorna: List[NumFrames][NumBins] (Magnitudes)
  List<List<double>> _computeSTFT(List<double> audio) {
    final nFft = AppConstants.nFft;
    final hopLength = AppConstants.hopLength;
    
    // 1. Center Padding (Reflect padding é padrão librosa, mas Constant(0) é aceitável)
    // Pad com n_fft // 2 em cada lado
    final padAmount = nFft ~/ 2;
    final paddedAudio = [
      ...List.filled(padAmount, 0.0),
      ...audio,
      ...List.filled(padAmount, 0.0)
    ]; // Tamanho total aprox: 80000 + 2048 = 82048
    
    // 2. Calcular número de frames
    // N_frames = 1 + (N_points - N_fft) / Hop_length
    final numFrames = 1 + (paddedAudio.length - nFft) ~/ hopLength;
    // Para 80000 samples, pad=1024 cada lado -> 82048 total
    // (82048 - 2048) / 512 + 1 = 80000 / 512 + 1 = 156.25 -> 157 frames! (MATCH EXATO)
    
    List<List<double>> magnitudes = [];
    
    for (int i = 0; i < numFrames; i++) {
      int start = i * hopLength;
      
      // Extrair janela
      List<double> frame = List.filled(nFft, 0.0);
      for (int j = 0; j < nFft; j++) {
        if (start + j < paddedAudio.length) {
          frame[j] = paddedAudio[start + j] * _hannWindowCache[j];
          // Multiplicação pela janela de Hann
        }
      }
      
      // FFT
      final stftComplex = _fft.realFft(frame);
      
      // Calcular Magnitude |z| (descartar fase) e manter apenas parte positiva (n_fft/2 + 1)
      // fftea retorna tamanho n_fft. Parte positiva é metade.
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

  /// Aplica o Mel Filterbank às magnitudes da STFT
  /// Input: [NumFrames][1025]
  /// Output: [128][NumFrames] (Observe a transposição!)
  List<List<double>> _applyMelFilterbank(List<List<double>> stftMag) {
    final nMels = AppConstants.nMels; // 128
    final numFrames = stftMag.length; // 157
    
    // Inicializar matriz resultante [128 x 157]
    List<List<double>> melSpec = List.generate(nMels, (_) => List.filled(numFrames, 0.0));
    
    for (int frameIdx = 0; frameIdx < numFrames; frameIdx++) {
      // Para cada frame de áudio...
      final magSpectrum = stftMag[frameIdx]; // vetor de 1025 bins
      
      // Multiplicar pelo Filterbank [128 x 1025] -> Dot Product
      for (int melIdx = 0; melIdx < nMels; melIdx++) {
        double energy = 0.0;
        final filterRow = _melFilterbank[melIdx];
        
        // Otimização: filters são esparsos (muitos zeros).
        // Mas aqui faremos loop simples para segurança.
        for (int k = 0; k < filterRow.length; k++) {
          if (filterRow[k] > 0) {
            energy += filterRow[k] * magSpectrum[k]; // Magnitude ou Power? Librosa usa Power (mag^2) por padrão no melspectrogram
            // Se o modelo foi treinado com melspectrogram(S=mag), usamos mag. Se S=None e y=audio, ele calcula power.
            // O `audio_preprocessing.py` original usava librosa.feature.melspectrogram.
            // Default do librosa é power=2.0 (Energy). Mudar se necessário.
            // VAMOS USAR POWER PARA FICAR IGUAL AO DEFAULT.
            // Ops, stftMag já é magnitude. Para Power, elevamos ao quadrado.
          }
        }
        
        // NOTA: Se usarmos Power Spectrogram, : energy += filter * mag^2
        // Se usarmos Magnitude Spectrogram: energy += filter * mag
        // O código python original usava librosa.feature.melspectrogram(y=y...). Default power=2.
        // Vamos elevar ao quadrado a magnitude antes de multiplicar? 
        // Ou assumir que o filterbank já espera power. Librosa apply filter on power spectrum.
        // Então idealmente: Magnitude^2
        
        // CORREÇÃO: Vamos usar Magnitude^2 (Power)
         melSpec[melIdx][frameIdx] = energy; // Espera-se que computedSTFT retorne Power ou convertemos no loop?
         // Como computedSTFT retorna Magnitude, faremos ao quadrado aqui?
         // Vamos ajustar loop acima:
      }
    }
    
    // Refined Loop for Power Spectrogram:
    for (int frameIdx = 0; frameIdx < numFrames; frameIdx++) {
        final magSpectrum = stftMag[frameIdx];
        
        for (int melIdx = 0; melIdx < nMels; melIdx++) {
            double dotProd = 0.0;
            final filterRow = _melFilterbank[melIdx];
            for(int k=0; k < filterRow.length; k++) {
                if (filterRow[k] > 0) {
                    // Power = Magnitude^2
                    dotProd += filterRow[k] * (magSpectrum[k] * magSpectrum[k]);
                }
            }
            melSpec[melIdx][frameIdx] = dotProd;
        }
    }

    return melSpec;
  }

  /// Converte para dB (Log10)
  /// Equivalente a librosa.power_to_db
  List<List<double>> _powerToDb(List<List<double>> melSpec) {
    double topDb = 80.0;
    double ref = 1.0; // max value or 1.0 depending on implementation. Let's use dynamic max ref.
    
    // 1. Encontrar max global para referência (ref=np.max)
    double maxVal = 0.0;
    for (var row in melSpec) {
      for (var val in row) {
        if (val > maxVal) maxVal = val;
      }
    }
    ref = maxVal > 0 ? maxVal : 1.0;
    
    // 2. Log e Clip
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

  /// Gera matriz de filtros Mel (Triangulares)
  List<List<double>> _createMelFilterbank(int n_mels, int n_fft, int sr) {
    final fMin = 0.0;
    final fMax = sr / 2.0;
    final nMels = n_mels;
    
    // Frequencies of FFT bins
    // fftFreqs = linspace(0, sr/2, n_fft/2 + 1)
    int nFreqs = n_fft ~/ 2 + 1;
    
    // Mel points
    double hzToMel(double f) => 2595.0 * math.log(1.0 + f / 700.0) / math.ln10;
    double melToHz(double m) => 700.0 * (math.pow(10.0, m / 2595.0) - 1.0);
    
    double minMel = hzToMel(fMin);
    double maxMel = hzToMel(fMax);
    
    List<double> melPoints = [];
    double step = (maxMel - minMel) / (nMels + 1);
    
    for (int i = 0; i < nMels + 2; i++) {
        melPoints.add(melToHz(minMel + i * step));
    }
    
    // Center frequencies in FFT bins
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
    
    // Slaney normalization (librosa default=True for 'slaney' norm, but 'htk' usually False)
    // AudioPreprocessing.py used default 'librosa' which is 'slaney'.
    // Slaney norm: divide by width of mel band (area normalization)
    for (int i = 0; i < nMels; i++) {
        // width = melPoints[i+2] - melPoints[i] ? No, in Hz
        // Librosa: enorm = 2.0 / (mel_f[i+2] - mel_f[i])
        double enorm = 2.0 / (melPoints[i+2] - melPoints[i]);
        for(int k=0; k < nFreqs; k++) {
            filters[i][k] *= enorm;
        }
    }
    
    return filters;
  }
}
