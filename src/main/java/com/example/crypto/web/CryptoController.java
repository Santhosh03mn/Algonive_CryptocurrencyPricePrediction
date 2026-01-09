package com.example.crypto.web;

import java.util.Map;

import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.CrossOrigin;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import com.example.crypto.service.CryptoLstmService;
import com.example.crypto.web.dto.ForecastResponse;
import com.example.crypto.web.dto.HistoryResponse;
import com.example.crypto.web.dto.MetricsResponse;

@RestController
@RequestMapping("/api/crypto")
@CrossOrigin(origins = "*")
public class CryptoController {

    private final CryptoLstmService service;

    public CryptoController(CryptoLstmService service) {
        this.service = service;
    }

    @GetMapping("/history")
    public HistoryResponse history() {
        return service.getHistory();
    }

    @GetMapping("/metrics")
    public MetricsResponse metrics() {
        return service.getMetrics();
    }

    @GetMapping("/forecast")
    public ForecastResponse forecast(@RequestParam(defaultValue = "30") int days) {
        return service.forecast(days);
    }

    @ExceptionHandler(Exception.class)
    public ResponseEntity<?> handleException(Exception e) {
        e.printStackTrace();
        return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                .body(Map.of("error", e.getMessage()));
    }
}