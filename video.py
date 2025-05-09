from manim import *

class QuoteReel(Scene):
    def construct(self):
        # Reel dimensions (9:16 aspect ratio)
        self.camera.frame_height = 16
        self.camera.frame_width = 9
        
        # Set background color to black
        self.camera.background_color = BLACK
        
        # Quote text (split into multiple lines if needed)
        quote_text = """
        "The only way to do great work is to love what you do."
        
        - Steve Jobs
        """
        
        # Create text object
        quote = Text(quote_text, font_size=48, color=WHITE, font="Arial")
        
        # Center the quote
        quote.move_to(ORIGIN)
        
        # Animate the text appearing
        self.play(Write(quote), run_time=2)
        self.wait(3)  # Show the quote for 3 seconds
        
        # Fade out
        self.play(FadeOut(quote), run_time=1)

# To render:
# manim -pql script.py QuoteReel --format=mp4