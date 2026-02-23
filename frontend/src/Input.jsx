import { useState } from "react";
import "./style/Input.css";
import Results from "./Results";

async function handleClick(setData, promptText) {
  const response = await fetch("http://localhost:5000/api/search", {
    method: "POST", 
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ query: promptText }), 
  }).then((res) => res.json());

  setData(response.results); 
}

function Input() {
	const [hotels, setHotels] = useState(null);
	const [prompt, setPrompt] = useState("");

	return (
		<>
			<div className="user-input">
				<div id="outer">
					<textarea type="text" placeholder="Enter your prompt here..." 
					value={prompt}
					onChange={(e) => setPrompt(e.target.value)}
					/>
				</div>
				<button onClick={() => handleClick(setHotels, prompt)}>Submit</button>
				{hotels && <Results data={hotels} />}
			</div>
		</>
	);
}

export default Input;
