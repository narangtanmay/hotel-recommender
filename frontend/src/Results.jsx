import "./style/Results.css";

function Result(props) {
	return (
		<div className="result-outer">
			<p>{props.text}</p>
		</div>
	);
}

function Results(props) {
	return (
		<div className="results-container">
			{props.data.map((hotel) => (
				<Result text={hotel} />
			))}
		</div>
	);
}

export default Results;
