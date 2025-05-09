import { Form, useActionData, useNavigation } from "react-router";
import { useState } from "react";

async function downloadSegment(youtubeUrl: string, segmentType: string) {
    try {
        const response = await fetch("http://localhost:5000/download", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                youtube_url: youtubeUrl,
                segment_type: segmentType
            }),
        });

        if (!response.ok) {
            throw new Error("Failed to download segment");
        }

        const blob = await response.blob();
        return URL.createObjectURL(blob);
    } catch (error) {
        console.error("Error downloading segment:", error);
        throw error;
    }
}

function AnalysisResults({ data }: { data: any }) {
    const [audioUrls, setAudioUrls] = useState<Record<string, string>>({});
    const [loading, setLoading] = useState<Record<string, boolean>>({});

    const handleDownload = async (segmentType: string) => {
        try {
            setLoading(prev => ({ ...prev, [segmentType]: true }));
            const url = await downloadSegment(data.youtube_url, segmentType);
            setAudioUrls(prev => ({ ...prev, [segmentType]: url }));
        } catch (error) {
            console.error(`Error downloading ${segmentType}:`, error);
        } finally {
            setLoading(prev => ({ ...prev, [segmentType]: false }));
        }
    };

    if (!data?.analysis) return null;

    const { analysis } = data;
    return (
        <div className="mt-8 p-4 bg-white rounded-lg shadow-md max-w-2xl w-full">
            <h2 className="text-xl font-semibold mb-4">Analysis Results</h2>

            {analysis.chorus && (
                <div className="mb-6 p-4 border rounded-lg">
                    <h3 className="font-medium mb-2">Chorus</h3>
                    <p>Start: {analysis.chorus.start.toFixed(2)}s</p>
                    <p>End: {analysis.chorus.end.toFixed(2)}s</p>
                    <div className="mt-2">
                        {audioUrls.chorus ? (
                            <div className="space-y-2">
                                <audio controls className="w-full">
                                    <source src={audioUrls.chorus} type="audio/mpeg" />
                                    Your browser does not support the audio element.
                                </audio>
                                <a
                                    href={audioUrls.chorus}
                                    download="chorus.mp3"
                                    className="inline-block bg-green-500 text-white px-4 py-2 rounded-md hover:bg-green-600"
                                >
                                    Download Chorus
                                </a>
                            </div>
                        ) : (
                            <button
                                onClick={() => handleDownload('chorus')}
                                disabled={loading.chorus}
                                className="bg-blue-500 text-white px-4 py-2 rounded-md hover:bg-blue-600 disabled:opacity-50"
                            >
                                {loading.chorus ? "Loading..." : "Load Chorus"}
                            </button>
                        )}
                    </div>
                </div>
            )}

            {analysis.best_vocal && (
                <div className="mb-6 p-4 border rounded-lg">
                    <h3 className="font-medium mb-2">Best Vocal Segment</h3>
                    <p>Start: {analysis.best_vocal.start.toFixed(2)}s</p>
                    <p>End: {analysis.best_vocal.end.toFixed(2)}s</p>
                    <div className="mt-2">
                        {audioUrls.vocal ? (
                            <div className="space-y-2">
                                <audio controls className="w-full">
                                    <source src={audioUrls.vocal} type="audio/mpeg" />
                                    Your browser does not support the audio element.
                                </audio>
                                <a
                                    href={audioUrls.vocal}
                                    download="vocal.mp3"
                                    className="inline-block bg-green-500 text-white px-4 py-2 rounded-md hover:bg-green-600"
                                >
                                    Download Vocal
                                </a>
                            </div>
                        ) : (
                            <button
                                onClick={() => handleDownload('vocal')}
                                disabled={loading.vocal}
                                className="bg-blue-500 text-white px-4 py-2 rounded-md hover:bg-blue-600 disabled:opacity-50"
                            >
                                {loading.vocal ? "Loading..." : "Load Vocal"}
                            </button>
                        )}
                    </div>
                </div>
            )}

            {analysis.mood && (
                <div className="mb-4">
                    <h3 className="font-medium">Mood</h3>
                    <p>{analysis.mood}</p>
                </div>
            )}

            {analysis.impactful_moment && (
                <div className="mb-4">
                    <h3 className="font-medium">Most Impactful Moment</h3>
                    <p>{analysis.impactful_moment.toFixed(2)}s</p>
                </div>
            )}
        </div>
    );
}

export async function action({ request }: { request: Request }) {
    const formData = await request.formData();
    const url = formData.get("url");

    if (!url) {
        return new Response(JSON.stringify({ error: "URL is required" }), {
            status: 400,
            headers: { "Content-Type": "application/json" }
        });
    }

    try {
        const response = await fetch("http://localhost:5000/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                youtube_url: url,
                category: "all"
            }),
        });

        if (!response.ok) {
            const error = await response.json();
            return new Response(JSON.stringify({ error: error.message || "Failed to analyze video" }), {
                status: response.status,
                headers: { "Content-Type": "application/json" }
            });
        }

        const data = await response.json();
        return new Response(JSON.stringify(data), {
            headers: { "Content-Type": "application/json" }
        });
    } catch (error) {
        return new Response(JSON.stringify({ error: "Failed to connect to server" }), {
            status: 500,
            headers: { "Content-Type": "application/json" }
        });
    }
}

export default function Index() {
    const actionData = useActionData();
    const navigation = useNavigation();
    const isAnalyzing = navigation.state === "submitting";

    return (
        <div className="flex flex-col items-center justify-center min-h-screen p-4">
            <h1 className="text-2xl font-bold mb-8">Youtube Chorus Extractor</h1>
            <Form method="post" className="flex gap-2 w-full max-w-2xl items-center justify-center">
                <input
                    className="border-2 border-gray-300 rounded-md p-2 flex-1"
                    placeholder="Youtube URL"
                    type="url"
                    name="url"
                    id="url"
                />
                <button
                    className="bg-blue-500 text-white rounded-md p-2 px-4 disabled:opacity-50"
                    type="submit"
                    disabled={isAnalyzing}
                >
                    {isAnalyzing ? "Analyzing..." : "Analyze"}
                </button>
            </Form>

            {actionData?.error && (
                <div className="mt-4 p-4 bg-red-100 text-red-700 rounded-md">
                    {actionData.error}
                </div>
            )}

            {actionData && !actionData.error && (
                <AnalysisResults data={actionData} />
            )}
        </div>
    );
}
