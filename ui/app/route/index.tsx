import { Form, useActionData, useNavigation } from "react-router";
import { useState } from "react";

async function downloadChorus(youtubeUrl: string, duration: number) {
    try {
        const response = await fetch("http://localhost:8000/download", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                youtube_url: youtubeUrl,
                segment_type: 'chorus',
                duration: duration
            }),
        });

        if (!response.ok) {
            throw new Error("Failed to download chorus");
        }

        const blob = await response.blob();
        return URL.createObjectURL(blob);
    } catch (error) {
        console.error("Error downloading chorus:", error);
        throw error;
    }
}

function ChorusPlayer({ data }: { data: any }) {
    const [audioUrl, setAudioUrl] = useState<string | null>(null);
    const [loading, setLoading] = useState(false);

    const handleDownload = async () => {
        try {
            setLoading(true);
            const url = await downloadChorus(data.youtube_url, data.duration);
            setAudioUrl(url);
        } catch (error) {
            console.error("Error downloading chorus:", error);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="mt-8 p-4 bg-white rounded-lg shadow-md max-w-2xl w-full">
            <h2 className="text-xl font-semibold mb-4">Chorus</h2>
            <div className="mt-2">
                {audioUrl ? (
                    <div className="space-y-2">
                        <audio controls className="w-full">
                            <source src={audioUrl} type="audio/mpeg" />
                            Your browser does not support the audio element.
                        </audio>
                        <a
                            href={audioUrl}
                            download="chorus.mp3"
                            className="inline-block bg-green-500 text-white px-4 py-2 rounded-md hover:bg-green-600"
                        >
                            Download Chorus
                        </a>
                    </div>
                ) : (
                    <button
                        onClick={handleDownload}
                        disabled={loading}
                        className="bg-blue-500 text-white px-4 py-2 rounded-md hover:bg-blue-600 disabled:opacity-50"
                    >
                        {loading ? "Hang on AI working on it..." : "Load Chorus"}
                    </button>
                )}
            </div>
        </div>
    );
}

export async function action({ request }: { request: Request }) {
    const formData = await request.formData();
    const url = formData.get("url");
    const duration = formData.get("duration");

    if (!url) {
        return new Response(JSON.stringify({ error: "URL is required" }), {
            status: 400,
            headers: { "Content-Type": "application/json" }
        });
    }

    return new Response(JSON.stringify({ youtube_url: url, duration: duration }), {
        headers: { "Content-Type": "application/json" }
    });
}

export default function Index() {
    const actionData = useActionData();
    const navigation = useNavigation();
    const isSubmitting = navigation.state === "submitting";

    return (
        <div className="flex flex-col items-center justify-center min-h-screen p-4">
            <h1 className="text-2xl font-bold mb-8">AI Music Chorus Extractor</h1>
            <Form method="post" className="flex gap-2 w-full max-w-2xl items-center justify-center">
                <input
                    className="border-2 border-gray-300 rounded-md p-2 flex-1"
                    placeholder="Youtube URL"
                    type="url"
                    name="url"
                    id="url"
                />
                <input className="border-2 border-gray-300 rounded-md p-2" type="number" defaultValue={20} name="duration" id="duration" />
                <button
                    className="bg-blue-500 text-white rounded-md p-2 px-4 disabled:opacity-50"
                    type="submit"
                    disabled={isSubmitting}
                >
                    {isSubmitting ? "Processing..." : "Get Chorus"}
                </button>
            </Form>

            {actionData?.error && (
                <div className="mt-4 p-4 bg-red-100 text-red-700 rounded-md">
                    {actionData.error}
                </div>
            )}

            {actionData && !actionData.error && (
                <ChorusPlayer data={actionData} />
            )}

            <div className="mt-8 p-6 bg-white rounded-lg shadow-md">
                <h2 className="text-2xl font-bold text-gray-800 mb-4">Future Version Features</h2>
                <ul className="space-y-3">
                    <li>Most watched port of the song</li>
                    <li className="flex items-center text-gray-700">
                        <span className="w-2 h-2 bg-blue-500 rounded-full mr-3"></span>
                        Chorus, Verse, Bridge, Drop, Breakdown, Outro
                    </li>
                    <li className="flex items-center text-gray-700">
                        <span className="w-2 h-2 bg-blue-500 rounded-full mr-3"></span>
                        Isolate vocals
                    </li>
                    <li className="flex items-center text-gray-700">
                        <span className="w-2 h-2 bg-blue-500 rounded-full mr-3"></span>
                        Isolate instrumental
                    </li>
                    <li className="flex items-center text-gray-700">
                        <span className="w-2 h-2 bg-blue-500 rounded-full mr-3"></span>
                        Isolate drums
                    </li>
                    <li className="flex items-center text-gray-700">
                        <span className="w-2 h-2 bg-blue-500 rounded-full mr-3"></span>
                        Isolate bass
                    </li>
                    <li className="flex items-center text-gray-700">
                        <span className="w-2 h-2 bg-blue-500 rounded-full mr-3"></span>
                        Isolate other
                    </li>
                </ul>
            </div>

        </div>
    );
}
