package com.example.crypto.web.dto;

import java.util.List;

public class HistoryResponse {
    public String symbol;
    public List<String> dates;   
    public List<Double> prices;
}
