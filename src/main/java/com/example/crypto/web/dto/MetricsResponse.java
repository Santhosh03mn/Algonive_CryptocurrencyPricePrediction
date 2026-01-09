package com.example.crypto.web.dto;

public class MetricsResponse {
    public String symbol;
    public double rmse;
    public double mae;
    public int trainSize;
    public int testSize;
    public String trainStartDate;
    public String trainEndDate;
    public String testStartDate;
    public String testEndDate;
    public String lastDate;
    public double lastPrice;
}
