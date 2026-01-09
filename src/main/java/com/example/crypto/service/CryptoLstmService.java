package com.example.crypto.service;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Instant;
import java.time.LocalDate;
import java.time.ZoneId;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;

import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.LSTM;
import org.deeplearning4j.nn.conf.layers.RnnOutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.springframework.stereotype.Service;

import com.example.crypto.web.dto.ForecastResponse;
import com.example.crypto.web.dto.HistoryResponse;
import com.example.crypto.web.dto.MetricsResponse;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

@Service
public class CryptoLstmService {

    private final String symbol = "BTC-USD";

    private List<LocalDate> dates = new ArrayList<>();
    private double[] closePrices;

    private double[] scaledPrices;
    private double minPrice;
    private double maxPrice;

    private MultiLayerNetwork net;

    private double rmse;
    private double mae;
    private int trainSize;
    private int testSize;
    private int nSamples;
    private int testStartIndex;

    // For evaluation
    private INDArray fullFeatures;
    private INDArray fullLabels;

    public CryptoLstmService() {
        try {
            try {
                loadPriceDataFromYahoo();
            } catch (Exception e) {
                System.out.println("WARN: Could not load BTC-USD from Yahoo Finance: " + e.getMessage());
                System.out.println("Using built-in sample BTC-USD data instead.");
                loadSamplePriceData();
            }

            buildAndTrainModel();
            evaluateModel();
        } catch (Exception e) {
            throw new RuntimeException("Failed to initialize LSTM model", e);
        }
    }

    private void loadPriceDataFromYahoo() throws Exception {
        String url = "https://query1.finance.yahoo.com/v8/finance/chart/BTC-USD?interval=1d&range=max";

        HttpClient client = HttpClient.newHttpClient();
        HttpRequest request = HttpRequest.newBuilder()
                .uri(new URI(url))
                .header("accept", "application/json")
                .GET()
                .build();

        System.out.println("Fetching BTC-USD history from Yahoo Finance...");
        HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());

        if (response.statusCode() != 200) {
            String body = response.body();
            if (body == null)
                body = "";
            String snippet = body.substring(0, Math.min(200, body.length()));
            throw new IllegalStateException(
                    "Yahoo Finance API returned status " + response.statusCode()
                            + ". Body: " + snippet);
        }

        String json = response.body();
        ObjectMapper mapper = new ObjectMapper();
        JsonNode root = mapper.readTree(json);

        JsonNode chart = root.path("chart");
        JsonNode resultArr = chart.path("result");
        if (!resultArr.isArray() || resultArr.size() == 0) {
            throw new IllegalStateException("Yahoo chart API: 'result' array is empty");
        }

        JsonNode first = resultArr.get(0);
        JsonNode timestamps = first.path("timestamp");
        JsonNode indicators = first.path("indicators").path("quote");
        if (!timestamps.isArray() || !indicators.isArray() || indicators.size() == 0) {
            throw new IllegalStateException("Yahoo chart API: missing timestamp or quote data");
        }
        JsonNode closeArr = indicators.get(0).path("close");
        if (!closeArr.isArray()) {
            throw new IllegalStateException("Yahoo chart API: 'close' array missing");
        }

        List<Double> pricesList = new ArrayList<>();
        List<LocalDate> dateList = new ArrayList<>();
        ZoneId utc = ZoneId.of("UTC");

        int len = Math.min(timestamps.size(), closeArr.size());
        for (int i = 0; i < len; i++) {
            JsonNode tsNode = timestamps.get(i);
            JsonNode cNode = closeArr.get(i);
            if (tsNode == null || cNode == null || cNode.isNull())
                continue;

            long epochSec = tsNode.asLong();
            double price = cNode.asDouble();

            LocalDate date = Instant.ofEpochSecond(epochSec)
                    .atZone(utc)
                    .toLocalDate();

            dateList.add(date);
            pricesList.add(price);
        }

        System.out.println("Fetched " + pricesList.size()
                + " BTC-USD price points from Yahoo Finance.");

        this.dates = dateList;
        this.closePrices = pricesList.stream().mapToDouble(d -> d).toArray();

        if (closePrices.length < 10) {
            throw new IllegalStateException("Not enough price data from Yahoo. Have "
                    + closePrices.length + " usable rows.");
        }

        normalizePrices();
    }

    private void loadSamplePriceData() {
        int n = 240; 
        List<LocalDate> dateList = new ArrayList<>();
        List<Double> pricesList = new ArrayList<>();

        LocalDate start = LocalDate.of(2021, 1, 1);
        double base = 30000.0;

        for (int i = 0; i < n; i++) {
            LocalDate d = start.plusDays(i);
            double trend = base + i * 80; 
            double osc = 3000 * Math.sin(i / 15.0);
            double price = trend + osc;
            if (price < 10000)
                price = 10000;
            dateList.add(d);
            pricesList.add(price);
        }

        this.dates = dateList;
        this.closePrices = pricesList.stream().mapToDouble(d -> d).toArray();

        System.out.println("Loaded " + closePrices.length + " synthetic BTC-USD prices (fallback).");

        normalizePrices();
    }

    private void normalizePrices() {
        if (closePrices == null || closePrices.length == 0) {
            throw new IllegalStateException("No prices to normalize.");
        }

        minPrice = Double.POSITIVE_INFINITY;
        maxPrice = Double.NEGATIVE_INFINITY;
        for (double v : closePrices) {
            if (v < minPrice)
                minPrice = v;
            if (v > maxPrice)
                maxPrice = v;
        }
        double range = maxPrice - minPrice;
        if (range == 0)
            range = 1.0;

        scaledPrices = new double[closePrices.length];
        for (int i = 0; i < closePrices.length; i++) {
            scaledPrices[i] = (closePrices[i] - minPrice) / range;
        }

        System.out.println("Normalized prices for " + symbol
                + " (min=" + minPrice + ", max=" + maxPrice + ")");
    }

    private void buildAndTrainModel() {
        int seriesLength = scaledPrices.length;
        nSamples = seriesLength - 1; 
        if (nSamples <= 0) {
            throw new IllegalStateException("Not enough samples after scaling.");
        }

        trainSize = (int) (nSamples * 0.8);
        testSize = nSamples - trainSize;
        testStartIndex = trainSize;

        System.out.println("Series length: " + seriesLength);
        System.out.println("nSamples: " + nSamples +
                " | trainSize: " + trainSize + " | testSize: " + testSize);

        INDArray featuresTrain = Nd4j.create(new int[] { 1, 1, trainSize }, 'f');
        INDArray labelsTrain = Nd4j.create(new int[] { 1, 1, trainSize }, 'f');
        INDArray featuresAll = Nd4j.create(new int[] { 1, 1, nSamples }, 'f');
        INDArray labelsAll = Nd4j.create(new int[] { 1, 1, nSamples }, 'f');

        for (int t = 0; t < nSamples; t++) {
            double in = scaledPrices[t];
            double out = scaledPrices[t + 1];

            featuresAll.putScalar(new int[] { 0, 0, t }, in);
            labelsAll.putScalar(new int[] { 0, 0, t }, out);

            if (t < trainSize) {
                featuresTrain.putScalar(new int[] { 0, 0, t }, in);
                labelsTrain.putScalar(new int[] { 0, 0, t }, out);
            }
        }

        int lstmLayerSize = 16;
        double learningRate = 0.01;

        MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
                .seed(123)
                .optimizationAlgo(OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
                .weightInit(org.deeplearning4j.nn.weights.WeightInit.XAVIER)
                .updater(new Adam(learningRate))
                .list()
                .layer(new LSTM.Builder()
                        .nIn(1)
                        .nOut(lstmLayerSize)
                        .activation(Activation.TANH)
                        .build())
                .layer(new RnnOutputLayer.Builder(LossFunctions.LossFunction.MSE)
                        .activation(Activation.IDENTITY)
                        .nIn(lstmLayerSize)
                        .nOut(1)
                        .build())
                .setInputType(InputType.recurrent(1))
                .build();

        net = new MultiLayerNetwork(conf);
        net.init();
        net.setListeners(new ScoreIterationListener(20));

        DataSet trainData = new DataSet(featuresTrain, labelsTrain);

        int epochs = 30;
        for (int i = 0; i < epochs; i++) {
            net.fit(trainData);
            System.out.println("Epoch " + (i + 1) + " complete");
        }

        this.fullFeatures = featuresAll;
        this.fullLabels = labelsAll;
    }

    private void evaluateModel() {
        INDArray outputAllScaled = net.output(fullFeatures);
        double sumSq = 0.0;
        double sumAbs = 0.0;
        int count = 0;

        for (int t = testStartIndex; t < nSamples; t++) {
            double actScaled = fullLabels.getDouble(0, 0, t);
            double predScaled = outputAllScaled.getDouble(0, 0, t);

            double act = denormalize(actScaled);
            double pred = denormalize(predScaled);

            double diff = pred - act;
            sumSq += diff * diff;
            sumAbs += Math.abs(diff);
            count++;
        }

        if (count == 0) {
            rmse = 0;
            mae = 0;
        } else {
            rmse = Math.sqrt(sumSq / count);
            mae = sumAbs / count;
        }

        System.out.println("Evaluation complete. RMSE=" + rmse + ", MAE=" + mae);
    }

    private double denormalize(double scaled) {
        return scaled * (maxPrice - minPrice) + minPrice;
    }

    public HistoryResponse getHistory() {
        HistoryResponse resp = new HistoryResponse();
        resp.symbol = symbol;
        resp.dates = dates.stream()
                .map(LocalDate::toString)
                .collect(Collectors.toList());
        List<Double> prices = new ArrayList<>();
        for (double v : closePrices)
            prices.add(v);
        resp.prices = prices;
        return resp;
    }

    public MetricsResponse getMetrics() {
        MetricsResponse m = new MetricsResponse();
        m.symbol = symbol;
        m.rmse = rmse;
        m.mae = mae;
        m.trainSize = trainSize;
        m.testSize = testSize;

        int nLab = nSamples;

        if (!dates.isEmpty()) {
            m.lastDate = dates.get(dates.size() - 1).toString();
            m.lastPrice = closePrices[closePrices.length - 1];

            int trainEndLabelIdx = trainSize - 1;
            int trainEndDateIdx = Math.min(trainEndLabelIdx + 1, dates.size() - 1);
            int trainStartDateIdx = 0;

            int testStartLabelIdx = testStartIndex;
            int testStartDateIdx = Math.min(testStartLabelIdx + 1, dates.size() - 1);
            int testEndLabelIdx = nLab - 1;
            int testEndDateIdx = Math.min(testEndLabelIdx + 1, dates.size() - 1);

            m.trainStartDate = dates.get(trainStartDateIdx).toString();
            m.trainEndDate = dates.get(trainEndDateIdx).toString();
            m.testStartDate = dates.get(testStartDateIdx).toString();
            m.testEndDate = dates.get(testEndDateIdx).toString();
        }

        return m;
    }

    public ForecastResponse forecast(int days) {
        if (days <= 0)
            days = 1;
        if (days > 90)
            days = 90; // cap horizon

        List<String> futureDates = new ArrayList<>();
        List<Double> futurePrices = new ArrayList<>();

        LocalDate lastDate = dates.get(dates.size() - 1);
        double currentScaled = scaledPrices[scaledPrices.length - 1];

        LocalDate currentDate = lastDate;
        for (int i = 0; i < days; i++) {
            INDArray in = Nd4j.create(new int[] { 1, 1, 1 }, 'f');
            in.putScalar(new int[] { 0, 0, 0 }, currentScaled);

            INDArray out = net.output(in, false);
            double nextScaled = out.getDouble(0, 0, 0);
            double nextPrice = denormalize(nextScaled);

            currentDate = currentDate.plusDays(1);
            futureDates.add(currentDate.toString());
            futurePrices.add(nextPrice);

            currentScaled = nextScaled;
        }

        ForecastResponse resp = new ForecastResponse();
        resp.symbol = symbol;
        resp.futureDates = futureDates;
        resp.futurePrices = futurePrices;
        return resp;
    }
}