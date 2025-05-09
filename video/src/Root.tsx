import { Composition } from "remotion";
import "./index.css";
import { QuoteReel } from "./QuoteReel";

// Each <Composition> is an entry in the sidebar!

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="QuoteReel"
      component={QuoteReel}
      durationInFrames={20 * 60}
      fps={30}
      width={1080}
      height={1920}
      defaultProps={{
        quote: "this quote is genreated by ai, and you should love this.",
        author: "Steve Jobs",
        youtubeUrl: "https://www.youtube.com/watch?v=a9Hxkc9YxGE", // From API
        duration: 20, // Optional duration in seconds
        fallbackAudio: "default-music.mp3", // Local fallback
      }}
    />
  );
};
