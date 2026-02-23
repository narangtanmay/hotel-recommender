import "./style/App.css";
import Input from "./Input.jsx";
import logo from "./assets/logo.png";

function App() {
	return (
		<>
			<img src={logo} alt="Clooless" id="logo" />
			<h1>Find your perfect stay.</h1>
			<Input />
		</>
	);
}

export default App;
