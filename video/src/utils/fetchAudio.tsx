export const fetchAudioFromAPI = async (
  youtubeUrl: string,
  duration?: number,
) => {
  try {
    const response = await fetch("http://api.snehaa.store/download", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        youtube_url: youtubeUrl,
        segment_type: "chorus",
        duration: duration,
      }),
    });

    if (!response.ok) {
      throw new Error(`API request failed with status ${response.status}`);
    }

    // Convert the response to a blob URL
    const audioBlob = await response.blob();
    const audioUrl = URL.createObjectURL(audioBlob);

    return audioUrl;
  } catch (error) {
    console.error("Error fetching audio:", error);
    throw error;
  }
};
