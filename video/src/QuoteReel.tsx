import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
  Audio,
  useAsset,
  staticFile,
} from "remotion";
import { useEffect, useState } from "react";
import { fetchAudioFromAPI } from "./utils/fetchAudio";

export const QuoteReel: React.FC<{
  quote: string;
  author: string;
  bgColor?: string;
  textColor?: string;
  youtubeUrl?: string; // Add YouTube URL prop
  duration?: number; // Add optional duration
  fallbackAudio?: string; // Local fallback audio
}> = ({
  quote,
  author,
  bgColor = "#000",
  textColor = "#fff",
  youtubeUrl,
  duration,
  fallbackAudio,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const [audioSrc, setAudioSrc] = useState<string | null>(null);

  // Fetch audio when component mounts or props change
  useEffect(() => {
    let isMounted = true;

    const fetchAudio = async () => {
      try {
        if (youtubeUrl) {
          const url = await fetchAudioFromAPI(youtubeUrl, duration);
          if (isMounted) setAudioSrc(url);
        } else if (fallbackAudio) {
          // Use local fallback audio if no YouTube URL provided
          if (isMounted) setAudioSrc(staticFile(fallbackAudio));
        }
      } catch (error) {
        console.error("Failed to load audio:", error);
        if (fallbackAudio && isMounted) {
          setAudioSrc(staticFile(fallbackAudio));
        }
      }
    };

    fetchAudio();

    return () => {
      isMounted = false;
      // Clean up blob URL when component unmounts
      if (audioSrc) URL.revokeObjectURL(audioSrc);
    };
  }, [youtubeUrl, duration, fallbackAudio]);

  // Animation code remains the same...
  const quoteProgress = spring({ frame, fps, config: { damping: 100 } });
  const quoteOpacity = interpolate(quoteProgress, [0, 1], [0, 1]);
  const quoteScale = interpolate(quoteProgress, [0, 1], [0.9, 1]);

  const authorProgress = spring({
    frame: frame - 15,
    fps,
    config: { damping: 100 },
  });
  const authorOpacity = interpolate(authorProgress, [0, 1], [0, 1]);
  const authorY = interpolate(authorProgress, [0, 1], [50, 0]);

  return (
    <AbsoluteFill style={{ backgroundColor: bgColor }}>
      {/* Audio component - only render when audioSrc is available */}
      {audioSrc && (
        <Audio
          src={audioSrc}
          volume={0.8}
          // Add additional audio props as needed
        />
      )}

      {/* Rest of your visual content */}
      <div className="h-full flex flex-col items-center justify-center px-20 text-center">
        <div
          style={{
            color: textColor,
            fontSize: 70,
            fontWeight: "bold",
            fontFamily: "Arial",
            opacity: quoteOpacity,
            transform: `scale(${quoteScale})`,
            marginBottom: 40,
            lineHeight: 1.4,
            textShadow: "2px 2px black",
          }}
        >
          {quote}
        </div>

        <div
          style={{
            color: textColor,
            fontSize: 50,
            fontStyle: "italic",
            opacity: authorOpacity,
            transform: `translateY(${authorY}px)`,
          }}
        >
          — {author}
        </div>
      </div>
    </AbsoluteFill>
  );
};
