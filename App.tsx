import { useEffect, useMemo, useRef, useState } from 'react';
import { StatusBar } from 'expo-status-bar';
import { ActivityIndicator, FlatList, Image, ScrollView, StyleSheet, Switch, Text, TouchableOpacity, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { CameraView, useCameraPermissions } from 'expo-camera';
import * as FileSystem from 'expo-file-system/legacy';
import '@tensorflow/tfjs-react-native';
import * as tf from '@tensorflow/tfjs';
import { decodeJpeg } from '@tensorflow/tfjs-react-native';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import { Buffer } from 'buffer';

 type Detection = {
  className: string;
  score: number;
  target: string;
  uri: string;
};

type RoundResult = {
  detection: Detection;
  success: boolean;
  timestamp: number;
};

type Session = {
  id: string;
  results: RoundResult[];
  score: number;
  startedAt: number;
};

const OBJECTIVES = ['laptop', 'cell phone', 'bottle', 'book', 'remote', 'chair', 'cup', 'mouse', 'keyboard', 'tv'];
const ROUND_TARGETS = 6;

export default function App() {
  const cameraRef = useRef<CameraView | null>(null);
  const [permission, requestPermission] = useCameraPermissions();
  const [isModelReady, setIsModelReady] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [model, setModel] = useState<cocoSsd.ObjectDetection | null>(null);
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [lastDetection, setLastDetection] = useState<Detection | null>(null);
  const [history, setHistory] = useState<Detection[]>([]);
  const [previewUri, setPreviewUri] = useState<string | null>(null);
  const [awaitingNext, setAwaitingNext] = useState(false);

  const [targetQueue, setTargetQueue] = useState<string[]>([]);
  const [targetIndex, setTargetIndex] = useState(0);
  const [sessionResults, setSessionResults] = useState<RoundResult[]>([]);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [sessionComplete, setSessionComplete] = useState(false);

  const currentTarget = targetQueue[targetIndex] ?? '...';

  const palette = useMemo(
    () =>
      theme === 'dark'
        ? {
            bg: '#0c1118',
            card: '#111827',
            accent: '#7dd3fc',
            text: '#e5e7eb',
            subtle: '#9ca3af',
            button: '#38bdf8',
          }
        : {
            bg: '#f5f7fb',
            card: '#ffffff',
            accent: '#2563eb',
            text: '#0f172a',
            subtle: '#475569',
            button: '#2563eb',
          },
    [theme],
  );

  useEffect(() => {
    const bootstrap = async () => {
      if (!permission) {
        await requestPermission();
      }
      await tf.ready();
      await tf.setBackend('rn-webgl');
      const loadedModel = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
      setModel(loadedModel);
      setIsModelReady(true);
      startSession();
    };

    bootstrap().catch((err) => console.error('Error initializing TensorFlow', err));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [permission, requestPermission]);

  const sampleTargets = () => {
    const copy = [...OBJECTIVES];
    for (let i = copy.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy.slice(0, ROUND_TARGETS);
  };

  const startSession = () => {
    const queue = sampleTargets();
    setTargetQueue(queue);
    setTargetIndex(0);
    setSessionResults([]);
    setSessionComplete(false);
    setAwaitingNext(false);
    setPreviewUri(null);
    setLastDetection(null);
  };

  const finalizeSession = (finalResults: RoundResult[]) => {
    const score = finalResults.filter((r) => r.success).length;
    const session: Session = {
      id: Date.now().toString(),
      results: finalResults,
      score,
      startedAt: Date.now(),
    };
    setSessions((prev) => [session, ...prev].slice(0, 5));
    setSessionComplete(true);
    setAwaitingNext(false);
  };

  const handleCapture = async () => {
    if (!cameraRef.current || !model || !isModelReady || isBusy || awaitingNext || sessionComplete) return;
    setIsBusy(true);
    try {
      const photo = await cameraRef.current.takePictureAsync({ skipProcessing: true });
      setPreviewUri(photo.uri);
      const predictions = await runDetection(photo.uri);
      const top = predictions[0];
      if (top) {
        const detection: Detection = {
          className: top.class,
          score: top.score,
          target: currentTarget,
          uri: photo.uri,
        };
        const success = top.class.toLowerCase() === currentTarget.toLowerCase();
        const round: RoundResult = { detection, success, timestamp: Date.now() };
        setLastDetection(detection);
        setHistory((prev) => [detection, ...prev].slice(0, 12));
        setSessionResults((prev) => {
          const updated = [...prev, round];
          if (targetIndex === targetQueue.length - 1) {
            finalizeSession(updated);
          }
          return updated;
        });
        setAwaitingNext(true);
      }
    } catch (error) {
      console.error('capture error', error);
    } finally {
      setIsBusy(false);
    }
  };

  const handleNext = () => {
    if (sessionComplete) {
      startSession();
      return;
    }
    if (!awaitingNext) return;
    const nextIndex = targetIndex + 1;
    setTargetIndex(nextIndex);
    setPreviewUri(null);
    setLastDetection(null);
    setAwaitingNext(false);
  };

  const runDetection = async (uri: string) => {
    const data = await FileSystem.readAsStringAsync(uri, { encoding: 'base64' });
    const imageBuffer = Buffer.from(data, 'base64');
    const imageTensor = decodeJpeg(new Uint8Array(imageBuffer));
    const predictions = await model!.detect(imageTensor);
    imageTensor.dispose();
    return predictions.sort((a, b) => b.score - a.score);
  };

  const cameraReady = !!permission?.granted && isModelReady && targetQueue.length > 0;
  const showBlocker = permission?.granted === false;
  const progressText = `${Math.min(targetIndex + 1, ROUND_TARGETS)}/${ROUND_TARGETS}`;
  const sessionStatus = sessionComplete ? 'Partida completa' : awaitingNext ? 'Revisa y pulsa Siguiente' : 'Listo para capturar';

  return (
    <SafeAreaView style={[styles.safe, { backgroundColor: palette.bg }]}>
      <StatusBar style={theme === 'dark' ? 'light' : 'dark'} />
      <ScrollView contentContainerStyle={{ paddingBottom: 32 }} showsVerticalScrollIndicator={false}>
        <View style={styles.header}>
          <View>
            <Text style={[styles.title, { color: palette.text }]}>Búsqueda del Tesoro</Text>
            <Text style={[styles.subtitle, { color: palette.subtle }]}>Objetivo {progressText} · {sessionStatus}</Text>
          </View>
          <View style={styles.switchRow}>
            <Text style={[styles.switchLabel, { color: palette.subtle }]}>Modo oscuro</Text>
            <Switch value={theme === 'dark'} onValueChange={(v) => setTheme(v ? 'dark' : 'light')} thumbColor={theme === 'dark' ? '#0ea5e9' : '#fff'} trackColor={{ false: '#cbd5e1', true: '#082f49' }} />
          </View>
        </View>

        <View style={[styles.targetCard, { backgroundColor: palette.card, borderColor: palette.accent }]}> 
          <Text style={[styles.targetLabel, { color: palette.subtle }]}>Tu misión</Text>
          <Text style={[styles.target, { color: palette.accent }]}>{currentTarget}</Text>
          <Text style={[styles.tip, { color: palette.subtle }]}>Enfoca bien, toma la foto y luego pulsa Siguiente para continuar.</Text>
        </View>

        <View style={[styles.cameraWrapper, { borderColor: palette.accent }]}> 
          {cameraReady ? (
            <CameraView
              ref={cameraRef}
              style={StyleSheet.absoluteFill}
              facing="back"
              ratio="16:9"
            />
          ) : (
            <View style={[StyleSheet.absoluteFill, styles.centered]}> 
              <ActivityIndicator color={palette.accent} size="large" />
              <Text style={{ color: palette.subtle, marginTop: 8 }}>{showBlocker ? 'Permiso de cámara requerido' : 'Cargando modelo...'}</Text>
            </View>
          )}
          {previewUri && <Image source={{ uri: previewUri }} style={StyleSheet.absoluteFill} />}
          <View style={[styles.scope, { borderColor: palette.accent }]} />
        </View>

        <TouchableOpacity style={[styles.captureButton, { backgroundColor: palette.button, opacity: cameraReady && !isBusy && !awaitingNext && !sessionComplete ? 1 : 0.6 }]} onPress={handleCapture} disabled={!cameraReady || isBusy || awaitingNext || sessionComplete}>
          {isBusy ? <ActivityIndicator color="#fff" /> : <Text style={styles.captureText}>Tomar foto</Text>}
        </TouchableOpacity>

        <TouchableOpacity style={[styles.captureButton, { backgroundColor: palette.card, borderWidth: 1, borderColor: palette.accent, opacity: sessionComplete ? 1 : awaitingNext ? 1 : 0.5 }]} onPress={handleNext} disabled={!awaitingNext && !sessionComplete}>
          <Text style={[styles.captureText, { color: palette.accent }]}>{sessionComplete ? 'Nueva partida' : 'Siguiente objeto'}</Text>
        </TouchableOpacity>

        {lastDetection && (
          <View style={[styles.resultCard, { backgroundColor: palette.card }]}> 
            <View style={styles.resultHeader}>
              <Text style={[styles.resultTitle, { color: palette.text }]}>Resultado</Text>
              <Text style={{ color: palette.subtle }}>
                {Math.round(lastDetection.score * 100)}% · {lastDetection.className}
              </Text>
            </View>
            <View style={styles.resultBody}>
              <Image source={{ uri: lastDetection.uri }} style={styles.thumb} />
              <View style={{ flex: 1 }}>
                <Text style={[styles.resultLabel, { color: palette.subtle }]}>Objetivo</Text>
                <Text style={[styles.resultValue, { color: palette.text }]}>{lastDetection.target}</Text>
                <Text style={[styles.resultLabel, { color: palette.subtle, marginTop: 4 }]}>Detectado</Text>
                <Text style={[styles.resultValue, { color: palette.text }]}>{lastDetection.className}</Text>
              </View>
            </View>
          </View>
        )}

        <Text style={[styles.sectionTitle, { color: palette.text }]}>Historial reciente</Text>
        <FlatList
          data={history}
          keyExtractor={(_, idx) => `d-${idx}`}
          horizontal
          showsHorizontalScrollIndicator={false}
          contentContainerStyle={{ paddingVertical: 8 }}
          renderItem={({ item }) => (
            <View style={[styles.historyItem, { backgroundColor: palette.card }]}> 
              <Image source={{ uri: item.uri }} style={styles.historyThumb} />
              <Text style={[styles.historyText, { color: palette.text }]} numberOfLines={1}>
                {item.className}
              </Text>
              <Text style={[styles.historySub, { color: palette.subtle }]}>vs {item.target}</Text>
              <Text style={[styles.historyScore, { color: palette.accent }]}>{Math.round(item.score * 100)}%</Text>
            </View>
          )}
        />

        <Text style={[styles.sectionTitle, { color: palette.text, marginTop: 8 }]}>Partidas</Text>
        {sessions.length === 0 ? (
          <Text style={{ color: palette.subtle, marginBottom: 8 }}>Juega una partida de 6 objetos y verás el resumen aquí.</Text>
        ) : (
          sessions.map((s) => (
            <View key={s.id} style={[styles.sessionCard, { backgroundColor: palette.card }]}> 
              <View style={styles.sessionHeader}>
                <Text style={[styles.sessionTitle, { color: palette.text }]}>Partida {new Date(s.startedAt).toLocaleTimeString()}</Text>
                <Text style={{ color: palette.accent }}>{s.score}/{s.results.length} aciertos</Text>
              </View>
              <View style={styles.sessionRow}>
                {s.results.map((r, idx) => (
                  <View key={`${s.id}-${idx}`} style={[styles.sessionPill, { backgroundColor: r.success ? '#0f766e' : '#4b5563' }]}> 
                    <Text style={{ color: '#e5e7eb', fontSize: 11 }}>{idx + 1}. {r.detection.className} ({Math.round(r.detection.score * 100)}%)</Text>
                  </View>
                ))}
              </View>
            </View>
          ))
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, paddingHorizontal: 16 },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingVertical: 12 },
  title: { fontSize: 20, fontWeight: '700' },
  switchRow: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  switchLabel: { fontSize: 14 },
  subtitle: { fontSize: 14, marginBottom: 12 },
  targetCard: { borderWidth: 1, borderRadius: 14, padding: 12, marginBottom: 12 },
  targetLabel: { fontSize: 13, textTransform: 'uppercase', letterSpacing: 0.5 },
  target: { fontSize: 22, fontWeight: '700', marginTop: 4 },
  tip: { fontSize: 13, marginTop: 6 },
  cameraWrapper: { height: 280, borderWidth: 1, borderRadius: 16, overflow: 'hidden', marginBottom: 12 },
  scope: { position: 'absolute', top: '25%', left: '15%', right: '15%', bottom: '25%', borderWidth: 1, borderStyle: 'dashed', borderRadius: 10 },
  centered: { alignItems: 'center', justifyContent: 'center' },
  captureButton: { paddingVertical: 14, borderRadius: 12, alignItems: 'center', marginBottom: 10 },
  captureText: { color: '#fff', fontWeight: '700', fontSize: 16 },
  resultCard: { borderRadius: 14, padding: 12, marginBottom: 12 },
  resultHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 },
  resultTitle: { fontSize: 16, fontWeight: '700' },
  resultBody: { flexDirection: 'row', gap: 10 },
  thumb: { width: 96, height: 96, borderRadius: 12, marginRight: 6 },
  resultLabel: { fontSize: 12, textTransform: 'uppercase', letterSpacing: 0.5 },
  resultValue: { fontSize: 16, fontWeight: '700' },
  sectionTitle: { fontSize: 16, fontWeight: '700', marginTop: 4 },
  historyItem: { width: 120, marginRight: 10, padding: 10, borderRadius: 12 },
  historyThumb: { width: '100%', height: 80, borderRadius: 10, marginBottom: 6 },
  historyText: { fontWeight: '700', fontSize: 13 },
  historySub: { fontSize: 12 },
  historyScore: { fontSize: 12, fontWeight: '700', marginTop: 4, textAlign: 'right' },
  sessionCard: { borderRadius: 12, padding: 10, marginBottom: 10 },
  sessionHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 },
  sessionTitle: { fontSize: 14, fontWeight: '700' },
  sessionRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  sessionPill: { paddingVertical: 6, paddingHorizontal: 8, borderRadius: 8 },
});
